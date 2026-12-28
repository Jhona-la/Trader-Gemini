use std::io;
use std::ptr::{null, null_mut};
use std::time::Instant;

use windows_sys::Win32::Foundation::{
    CloseHandle, ERROR_ALREADY_EXISTS, GetLastError, HANDLE, SetLastError, WAIT_FAILED,
    WAIT_OBJECT_0, WAIT_TIMEOUT,
};
use windows_sys::Win32::System::Threading::{
    CreateMutexW, CreateSemaphoreW, ReleaseSemaphore, WaitForSingleObject,
};

const GUARD_NAME: &str = r"Local\PC-Turbo-turbo_guardian";
const SEMAPHORE_BASIC_INFORMATION: i32 = 0;

#[repr(C)]
struct SemaphoreBasicInformation {
    current_count: i32,
    maximum_count: i32,
}

#[link(name = "ntdll")]
unsafe extern "system" {
    fn NtQuerySemaphore(
        semaphore: HANDLE,
        information_class: i32,
        information: *mut SemaphoreBasicInformation,
        information_length: u32,
        return_length: *mut u32,
    ) -> i32;
}

struct OwnedHandle(HANDLE);

impl OwnedHandle {
    fn from_created(raw: HANDLE, last_error: u32) -> io::Result<(Self, bool)> {
        if raw.is_null() {
            return Err(io::Error::from_raw_os_error(last_error as i32));
        }
        Ok((Self(raw), last_error == ERROR_ALREADY_EXISTS))
    }
}

impl Drop for OwnedHandle {
    fn drop(&mut self) {
        unsafe { CloseHandle(self.0) };
    }
}

pub struct Pool {
    semaphore: OwnedHandle,
    _singleton: OwnedHandle,
    capacity: u32,
    held: u32,
    #[cfg(test)]
    existing: bool,
}

impl Pool {
    pub fn new(name: &str, capacity: u32) -> io::Result<Self> {
        Self::with_names(name, GUARD_NAME, capacity)
    }

    fn with_names(name: &str, guard_name: &str, capacity: u32) -> io::Result<Self> {
        if name.is_empty() || name.contains('\0') || capacity == 0 || capacity > i32::MAX as u32 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "nombre o capacidad del pool inválidos",
            ));
        }
        let mutex_name: Vec<u16> = guard_name.encode_utf16().chain([0]).collect();
        let semaphore_name: Vec<u16> = name.encode_utf16().chain([0]).collect();
        // The lifetime of the named mutex handle, rather than thread ownership,
        // excludes another active Rust guardian in this Windows session.
        let (singleton, duplicate) = unsafe {
            SetLastError(0);
            let raw = CreateMutexW(null(), 0, mutex_name.as_ptr());
            OwnedHandle::from_created(raw, GetLastError())?
        };
        if duplicate {
            return Err(io::Error::new(
                io::ErrorKind::AlreadyExists,
                "ya hay un turbo_guardian activo en esta sesión",
            ));
        }
        let (semaphore, existing) = unsafe {
            SetLastError(0);
            let raw = CreateSemaphoreW(
                null(),
                capacity as i32,
                capacity as i32,
                semaphore_name.as_ptr(),
            );
            OwnedHandle::from_created(raw, GetLastError())?
        };
        let pool = Self {
            semaphore,
            _singleton: singleton,
            capacity,
            held: 0,
            #[cfg(test)]
            existing,
        };
        if existing {
            // CreateSemaphoreW ignores the requested capacity on adoption.
            pool.available()?;
        }
        Ok(pool)
    }

    pub fn held(&self) -> u32 {
        self.held
    }

    #[cfg(test)]
    pub fn existing(&self) -> bool {
        self.existing
    }

    pub fn adjust(&mut self, target: u32) -> io::Result<()> {
        self.check_target(target)?;
        if self.held > target {
            self.release(self.held - target)?;
            self.held = target;
        }
        while self.held < target && self.acquire_one(0)? {}
        Ok(())
    }

    pub fn wait_until(&mut self, target: u32, until: Instant) -> io::Result<()> {
        self.wait_until_with(target, until, Instant::now, Self::acquire_one)
    }

    fn wait_until_with(
        &mut self,
        target: u32,
        until: Instant,
        mut now: impl FnMut() -> Instant,
        mut acquire: impl FnMut(&mut Self, u32) -> io::Result<bool>,
    ) -> io::Result<()> {
        self.check_target(target)?;
        while self.held < target {
            let remaining = until.saturating_duration_since(now());
            if remaining.is_zero() {
                break;
            }
            let milliseconds = remaining
                .as_nanos()
                .div_ceil(1_000_000)
                .min(u128::from(u32::MAX - 1)) as u32;
            if !acquire(self, milliseconds)? {
                break;
            }
        }
        Ok(())
    }

    pub fn recover_idle(
        &mut self,
        still_idle: impl FnOnce() -> io::Result<bool>,
    ) -> io::Result<u32> {
        let available_before = self.available()?;
        let missing = (self.capacity - self.held)
            .checked_sub(available_before)
            .ok_or_else(|| io::Error::other("el pool tiene más fichas de las esperadas"))?;
        if missing == 0 || !still_idle()? || self.available()? != available_before {
            return Ok(0);
        }
        // Restore only the stable observed deficit. Current available permits
        // stay in the semaphore, so a new consumer can still acquire them.
        self.release(missing)?;
        Ok(missing)
    }

    fn check_target(&self, target: u32) -> io::Result<()> {
        if target > self.capacity {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "el objetivo excede la capacidad del pool",
            ));
        }
        Ok(())
    }

    fn available(&self) -> io::Result<u32> {
        let mut info = SemaphoreBasicInformation {
            current_count: 0,
            maximum_count: 0,
        };
        let status = unsafe {
            NtQuerySemaphore(
                self.semaphore.0,
                SEMAPHORE_BASIC_INFORMATION,
                &mut info,
                size_of::<SemaphoreBasicInformation>() as u32,
                null_mut(),
            )
        };
        if status < 0 {
            return Err(io::Error::other(format!(
                "NtQuerySemaphore falló con NTSTATUS 0x{:08X}",
                status as u32
            )));
        }
        if info.maximum_count != self.capacity as i32 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "capacidad del pool existente incompatible: esperada {}, obtenida {}",
                    self.capacity, info.maximum_count
                ),
            ));
        }
        if !(0..=info.maximum_count).contains(&info.current_count) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "conteo inválido del pool",
            ));
        }
        Ok(info.current_count as u32)
    }

    fn acquire_one(&mut self, timeout: u32) -> io::Result<bool> {
        match unsafe { WaitForSingleObject(self.semaphore.0, timeout) } {
            WAIT_OBJECT_0 => {
                self.held += 1;
                Ok(true)
            }
            WAIT_TIMEOUT => Ok(false),
            WAIT_FAILED => Err(io::Error::last_os_error()),
            status => Err(io::Error::other(format!(
                "resultado de espera inesperado: {status}"
            ))),
        }
    }

    fn release(&self, count: u32) -> io::Result<()> {
        if count > 0 && unsafe { ReleaseSemaphore(self.semaphore.0, count as i32, null_mut()) } == 0
        {
            return Err(io::Error::last_os_error());
        }
        Ok(())
    }
}

impl Drop for Pool {
    fn drop(&mut self) {
        // A failed batch release is atomic, so even valid free slots would stay
        // empty. Return our permits individually instead. On TOO_MANY_POSTS the
        // semaphore is already full: stop rather than retry after a consumer
        // makes space and duplicate a permit already posted by another client.
        // adjust/recover_idle still propagate release errors without changing
        // their balances. Other OS errors are reported, never treated as success.
        while self.held > 0 {
            if let Err(error) = self.release(1) {
                eprintln!(
                    "turbo_guardian: devolución de fichas al salir falló (retenidas={}): {error}",
                    self.held
                );
                break;
            }
            self.held -= 1;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::time::{Duration, SystemTime, UNIX_EPOCH};
    use windows_sys::Win32::Foundation::ERROR_TOO_MANY_POSTS;

    const CAPACITY: u32 = 4;

    struct Names {
        semaphore: String,
        mutex: String,
    }

    impl Names {
        fn unique() -> Self {
            static NEXT: AtomicU64 = AtomicU64::new(0);
            let nonce = format!(
                r"Local\PC-Turbo-turbo_guardian-test-{}-{}-{}",
                std::process::id(),
                SystemTime::now()
                    .duration_since(UNIX_EPOCH)
                    .unwrap()
                    .as_nanos(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            );
            Self {
                semaphore: format!("{nonce}-semaphore"),
                mutex: format!("{nonce}-mutex"),
            }
        }

        fn pool(&self, capacity: u32) -> io::Result<Pool> {
            Pool::with_names(&self.semaphore, &self.mutex, capacity)
        }

        fn semaphore(&self, capacity: u32) -> (OwnedHandle, bool) {
            let name: Vec<u16> = self.semaphore.encode_utf16().chain([0]).collect();
            unsafe {
                SetLastError(0);
                let raw = CreateSemaphoreW(null(), capacity as i32, capacity as i32, name.as_ptr());
                OwnedHandle::from_created(raw, GetLastError()).unwrap()
            }
        }
    }

    // A raw acquisition represents a client, not a guardian-held permit.
    fn take_client_permit(semaphore: HANDLE) {
        assert_eq!(unsafe { WaitForSingleObject(semaphore, 0) }, WAIT_OBJECT_0);
    }

    fn post_client_permits(semaphore: HANDLE, count: u32) {
        assert_ne!(
            unsafe { ReleaseSemaphore(semaphore, count as i32, null_mut()) },
            0
        );
    }

    #[test]
    fn adjust_reaches_higher_and_lower_targets() {
        let names = Names::unique();
        let mut pool = names.pool(CAPACITY).unwrap();
        assert!(!pool.existing());
        for target in [CAPACITY - 1, 1, CAPACITY, 0] {
            pool.adjust(target).unwrap();
            assert_eq!(pool.held(), target);
            assert_eq!(pool.available().unwrap(), CAPACITY - target);
        }
        assert_eq!(
            pool.adjust(CAPACITY + 1).unwrap_err().kind(),
            io::ErrorKind::InvalidInput
        );
        assert_eq!((pool.held(), pool.available().unwrap()), (0, CAPACITY));
    }

    #[test]
    fn adjust_only_retains_available_permits_and_can_finish_later() {
        let names = Names::unique();
        let mut pool = names.pool(CAPACITY).unwrap();
        take_client_permit(pool.semaphore.0);
        pool.adjust(CAPACITY).unwrap();
        assert_eq!((pool.held(), pool.available().unwrap()), (CAPACITY - 1, 0));
        post_client_permits(pool.semaphore.0, 1);
        pool.adjust(CAPACITY).unwrap();
        assert_eq!((pool.held(), pool.available().unwrap()), (CAPACITY, 0));
    }

    #[test]
    fn wait_until_does_not_acquire_after_the_tick_deadline() {
        let names = Names::unique();
        let mut pool = names.pool(CAPACITY).unwrap();
        pool.wait_until(CAPACITY, Instant::now()).unwrap();
        assert_eq!((pool.held(), pool.available().unwrap()), (0, CAPACITY));
    }

    #[test]
    fn wait_until_reuses_the_same_tick_deadline_after_each_acquisition() {
        let names = Names::unique();
        let mut pool = names.pool(CAPACITY).unwrap();
        let start = Instant::now();
        let until = start + Duration::from_millis(100);
        let mut times = [start, start + Duration::from_millis(60), until].into_iter();
        let mut timeouts = Vec::new();
        pool.wait_until_with(
            CAPACITY,
            until,
            || times.next().expect("wait continued past the tick"),
            |pool, timeout| {
                timeouts.push(timeout);
                pool.acquire_one(0)
            },
        )
        .unwrap();
        assert_eq!(timeouts, [100, 40]);
        assert_eq!((pool.held(), pool.available().unwrap()), (2, CAPACITY - 2));
    }

    #[test]
    fn wait_until_stops_at_the_tick_when_clients_hold_the_pool() {
        let names = Names::unique();
        let mut pool = names.pool(CAPACITY).unwrap();
        for _ in 0..CAPACITY {
            take_client_permit(pool.semaphore.0);
        }
        let tick = Duration::from_millis(80);
        let start = Instant::now();
        pool.wait_until(CAPACITY, start + tick).unwrap();
        let elapsed = start.elapsed();
        // The OS scheduler can return us late, and Windows counts its waits in
        // clock steps of 15,6 ms: they can also end one step early. This is a
        // bounded wait test, not a hard real-time guarantee.
        let step = Duration::from_millis(16);
        assert!(
            elapsed + step >= tick,
            "returned before the timeout: {elapsed:?}"
        );
        assert!(
            elapsed < tick * 4,
            "wait exceeded the tick tolerance: {elapsed:?}"
        );
        assert_eq!((pool.held(), pool.available().unwrap()), (0, 0));
        post_client_permits(pool.semaphore.0, CAPACITY);
    }

    #[test]
    fn recover_idle_restores_only_the_stable_deficit_once() {
        let names = Names::unique();
        let mut pool = names.pool(CAPACITY).unwrap();
        pool.adjust(1).unwrap();
        take_client_permit(pool.semaphore.0);
        take_client_permit(pool.semaphore.0);
        assert_eq!(pool.available().unwrap(), 1);
        assert_eq!(pool.recover_idle(|| Ok(true)).unwrap(), 2);
        assert_eq!((pool.held(), pool.available().unwrap()), (1, CAPACITY - 1));
        assert_eq!(
            pool.recover_idle(|| panic!("no deficit to confirm"))
                .unwrap(),
            0
        );
        assert_eq!((pool.held(), pool.available().unwrap()), (1, CAPACITY - 1));
    }

    #[test]
    fn recover_idle_does_not_refill_when_compilers_are_present() {
        let names = Names::unique();
        let mut pool = names.pool(CAPACITY).unwrap();
        take_client_permit(pool.semaphore.0);
        assert_eq!(pool.recover_idle(|| Ok(false)).unwrap(), 0);
        assert_eq!((pool.held(), pool.available().unwrap()), (0, CAPACITY - 1));
    }

    #[test]
    fn recover_idle_does_not_refill_when_the_count_increases() {
        let names = Names::unique();
        let mut pool = names.pool(CAPACITY).unwrap();
        take_client_permit(pool.semaphore.0);
        take_client_permit(pool.semaphore.0);
        let semaphore = pool.semaphore.0;
        assert_eq!(
            pool.recover_idle(|| {
                post_client_permits(semaphore, 1);
                Ok(true)
            })
            .unwrap(),
            0
        );
        assert_eq!((pool.held(), pool.available().unwrap()), (0, CAPACITY - 1));
    }

    #[test]
    fn recover_idle_does_not_refill_when_the_count_decreases() {
        let names = Names::unique();
        let mut pool = names.pool(CAPACITY).unwrap();
        take_client_permit(pool.semaphore.0);
        let semaphore = pool.semaphore.0;
        assert_eq!(
            pool.recover_idle(|| {
                take_client_permit(semaphore);
                Ok(true)
            })
            .unwrap(),
            0
        );
        assert_eq!((pool.held(), pool.available().unwrap()), (0, CAPACITY - 2));
    }

    #[test]
    fn recover_idle_propagates_failed_compiler_observation_without_refilling() {
        let names = Names::unique();
        let mut pool = names.pool(CAPACITY).unwrap();
        take_client_permit(pool.semaphore.0);
        let error = pool
            .recover_idle(|| Err(io::Error::other("snapshot failed")))
            .unwrap_err();
        assert_eq!(error.to_string(), "snapshot failed");
        assert_eq!((pool.held(), pool.available().unwrap()), (0, CAPACITY - 1));
    }

    #[test]
    fn adoption_rejects_an_incompatible_existing_capacity_and_releases_the_mutex() {
        let names = Names::unique();
        let (semaphore, existing) = names.semaphore(CAPACITY - 1);
        assert!(!existing);
        take_client_permit(semaphore.0);
        let error = names
            .pool(CAPACITY)
            .err()
            .expect("incompatible capacity accepted");
        assert_eq!(error.kind(), io::ErrorKind::InvalidData);
        let pool = names.pool(CAPACITY - 1).unwrap();
        assert!(pool.existing());
        assert_eq!((pool.held(), pool.available().unwrap()), (0, CAPACITY - 2));
    }

    #[test]
    fn singleton_rejects_a_second_instance_until_the_first_is_dropped() {
        let names = Names::unique();
        let pool = names.pool(CAPACITY).unwrap();
        let error = names
            .pool(CAPACITY)
            .err()
            .expect("second instance accepted");
        assert_eq!(error.kind(), io::ErrorKind::AlreadyExists);
        drop(pool);
        assert!(names.pool(CAPACITY).is_ok());
    }

    #[test]
    fn drop_returns_every_retained_permit_without_duplicating_client_permits() {
        let names = Names::unique();
        let mut pool = names.pool(CAPACITY).unwrap();
        let (observer, existing) = names.semaphore(CAPACITY);
        assert!(existing);
        take_client_permit(observer.0);
        pool.adjust(CAPACITY).unwrap();
        assert_eq!(pool.held(), CAPACITY - 1);
        drop(pool);
        let pool = names.pool(CAPACITY).unwrap();
        assert_eq!((pool.held(), pool.available().unwrap()), (0, CAPACITY - 1));
        post_client_permits(observer.0, 1);
        assert_eq!(pool.available().unwrap(), CAPACITY);
        for _ in 0..CAPACITY {
            take_client_permit(observer.0);
        }
        assert_eq!(unsafe { WaitForSingleObject(observer.0, 0) }, WAIT_TIMEOUT);
        post_client_permits(observer.0, CAPACITY);
    }

    #[test]
    fn overflow_in_adjust_is_atomic_and_keeps_the_retained_balance_for_retry() {
        let names = Names::unique();
        let mut pool = names.pool(CAPACITY).unwrap();
        pool.adjust(CAPACITY - 1).unwrap();
        // Deliberately emulate a broken client posting an extra permit.
        post_client_permits(pool.semaphore.0, 1);
        let before = (pool.held(), pool.available().unwrap());
        let error = pool.adjust(0).unwrap_err();
        assert_eq!(error.raw_os_error(), Some(ERROR_TOO_MANY_POSTS as i32));
        assert_eq!((pool.held(), pool.available().unwrap()), before);
        // Remove the spurious post. A retry returns each owned permit once.
        take_client_permit(pool.semaphore.0);
        pool.adjust(0).unwrap();
        assert_eq!((pool.held(), pool.available().unwrap()), (0, CAPACITY));
    }

    #[test]
    fn drop_after_overflow_fills_free_slots_and_stops_at_capacity() {
        let names = Names::unique();
        let mut pool = names.pool(CAPACITY).unwrap();
        let (_observer, existing) = names.semaphore(CAPACITY);
        assert!(existing);
        pool.adjust(CAPACITY - 1).unwrap();
        post_client_permits(pool.semaphore.0, 1);
        assert_eq!(
            pool.adjust(0).unwrap_err().raw_os_error(),
            Some(ERROR_TOO_MANY_POSTS as i32)
        );
        drop(pool);
        let mut pool = names.pool(CAPACITY).unwrap();
        assert_eq!((pool.held(), pool.available().unwrap()), (0, CAPACITY));
        assert_eq!(pool.recover_idle(|| Ok(true)).unwrap(), 0);
    }

    #[test]
    fn drop_does_not_repost_retained_permits_into_an_already_full_semaphore() {
        let names = Names::unique();
        let mut pool = names.pool(CAPACITY).unwrap();
        let (_observer, existing) = names.semaphore(CAPACITY);
        assert!(existing);
        pool.adjust(CAPACITY).unwrap();
        post_client_permits(pool.semaphore.0, CAPACITY);
        drop(pool);
        let pool = names.pool(CAPACITY).unwrap();
        assert_eq!((pool.held(), pool.available().unwrap()), (0, CAPACITY));
    }
}
