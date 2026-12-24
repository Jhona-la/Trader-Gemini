use super::{
    Result, bad,
    capture::seal_bundle,
    contract::{self, Artifact, Bundle, Contract, Instrument, ObservedVersion, Role, digest},
    core_path::{CorePath, Microstructure},
    history::CausalHistory,
    replay::{MacroRow, Replay, Sample, purge_and_holdout},
    require,
};
use serde::Serialize;
use serde_json::json;
use sha2::{Digest, Sha256};
use std::{
    collections::BTreeMap,
    fs::{File, OpenOptions},
    io::{Read, Write},
    path::{Path, PathBuf},
};

#[derive(Clone, Serialize)]
pub struct Arrays {
    pub feats: Vec<Vec<f32>>,
    pub labels: Vec<f64>,
    pub persist: Vec<f64>,
    pub ts: Vec<u64>,
}
fn arrays(samples: &[Sample]) -> Arrays {
    Arrays {
        feats: samples.iter().map(|s| s.frozen.features.clone()).collect(),
        labels: samples.iter().map(|s| s.label).collect(),
        persist: samples.iter().map(|s| s.frozen.baseline).collect(),
        ts: samples.iter().map(|s| s.frozen.t).collect(),
    }
}

pub struct ObservedSession {
    partitions: BTreeMap<String, Arrays>,
    histories: BTreeMap<String, CausalHistory>,
    version: ObservedVersion,
    pub out_dir: PathBuf,
    pub contract_sha256: String,
    pub evidence: PathBuf,
}

fn read_bounded(path: &Path, max: usize) -> Result<Vec<u8>> {
    require(
        !path
            .to_string_lossy()
            .to_ascii_lowercase()
            .ends_with(".partial"),
        "partial no admitido",
    )?;
    let f = File::open(path)?;
    require(
        f.metadata()?.len() <= max as u64,
        "manifiesto excede presupuesto",
    )?;
    let mut bytes = Vec::new();
    f.take(
        (max as u64)
            .checked_add(1)
            .ok_or_else(|| bad("limite desborda"))?,
    )
    .read_to_end(&mut bytes)?;
    require(bytes.len() <= max, "manifiesto crecio al leer")?;
    Ok(bytes)
}
fn flag<'a>(args: &'a [String], name: &str) -> Result<&'a str> {
    args.iter()
        .position(|a| a == name)
        .and_then(|i| args.get(i + 1))
        .map(String::as_str)
        .ok_or_else(|| bad(&format!("falta {name}")))
}

#[derive(Clone, Debug, Serialize)]
pub struct EmbargoReceipt {
    pub role: Role,
    pub boundary_ms: u64,
    pub embargo_start_ms: u64,
    pub embargo_end_exclusive_ms: u64,
    pub before: usize,
    pub excluded: usize,
    pub retained: usize,
}

fn partition_paths(args: &[String]) -> Result<Vec<String>> {
    let paths: Vec<String> = contract::ROLE_FLAGS
        .iter()
        .map(|(name, _)| flag(args, name).map(str::to_owned))
        .collect::<Result<_>>()?;
    require(
        paths.iter().all(|p| !p.is_empty())
            && paths
                .iter()
                .collect::<std::collections::BTreeSet<_>>()
                .len()
                == paths.len(),
        "rutas de roles ausentes o repetidas",
    )?;
    Ok(paths)
}

/// Embargo a nivel de muestra con las fronteras declaradas, antes de los arrays.
/// No se desplaza la frontera a la primera muestra disponible tras calentamiento.
pub fn admit_partition_samples(
    bundles: &[Bundle],
    samples: &mut [Vec<Sample>],
    horizon_ms: u64,
) -> Result<Vec<EmbargoReceipt>> {
    contract::validate_roles(bundles)?;
    require(
        horizon_ms > 0 && samples.len() == bundles.len(),
        "particiones/horizonte ausentes",
    )?;
    for (bundle, rows) in bundles.iter().zip(samples.iter()) {
        require(
            rows.iter().all(|s| {
                s.frozen.t >= bundle.score_start_ms
                    && s.frozen.t < bundle.score_end_ms
                    && s.frozen.t.checked_add(horizon_ms) == Some(s.frozen.label_end)
                    && s.frozen.label_end <= bundle.score_end_ms
            }) && rows
                .windows(2)
                .all(|pair| pair[0].frozen.t < pair[1].frozen.t),
            "muestras fuera de rol, horizonte discrepante o reloj no creciente",
        )?;
    }
    let mut receipts = Vec::new();
    for i in 0..bundles.len() - 1 {
        let boundary = bundles[i + 1].score_start_ms;
        let start = boundary
            .checked_sub(horizon_ms)
            .ok_or_else(|| bad("embargo desborda frontera"))?;
        let before = samples[i].len();
        // En el rol izquierdo t < frontera. t == frontera - horizonte se excluye.
        samples[i].retain(|s| s.frozen.t < start);
        receipts.push(EmbargoReceipt {
            role: bundles[i].role.clone(),
            boundary_ms: boundary,
            embargo_start_ms: start,
            embargo_end_exclusive_ms: boundary,
            before,
            excluded: before - samples[i].len(),
            retained: samples[i].len(),
        });
    }
    require(
        samples.iter().all(|rows| !rows.is_empty()),
        "particion sin muestras tras embargo",
    )?;
    for pair in samples.windows(2) {
        let end = pair[0]
            .iter()
            .map(|s| s.frozen.label_end)
            .max()
            .ok_or_else(|| bad("particion sin muestras tras embargo"))?;
        require(
            pair[1][0].frozen.t > end,
            "holdout no posterior al fin informacional previo",
        )?;
    }
    Ok(receipts)
}

impl ObservedSession {
    /// No abre datos ni crea carpetas hasta validar selector, CLI y roles.
    pub fn prepare(args: &mut Vec<String>, micro: Microstructure) -> Result<Self> {
        let version = contract::input_spec(args)?
            .observed_version()
            .ok_or_else(|| bad("selector observado requerido"))?;
        let contract_path = PathBuf::from(flag(args, "--observed-contract")?);
        // El limite del propio bootstrap se declara en CLI, no se elige aqui.
        let budget: usize = flag(args, "--manifest-budget-bytes")?
            .parse()
            .map_err(|_| bad("presupuesto bootstrap invalido"))?;
        require(budget > 0, "presupuesto bootstrap ausente")?;
        let contract_bytes = read_bounded(&contract_path, budget)?;
        let c: Contract = serde_json::from_slice(&contract_bytes)?;
        require(
            c.version()? == version,
            "selector observado discrepa del contrato",
        )?;
        c.validate()?;
        c.validate_training_warmup()?;
        require(
            budget == c.limits.manifest_bytes,
            "bootstrap discrepa de medicion congelada",
        )?;
        contract::observed_cli(args, &c)?;
        c.verify_dependencies()?;
        let hash = format!("{:x}", Sha256::digest(&contract_bytes));
        let paths = partition_paths(args)?;
        let mut bundles = Vec::new();
        for (path, (_, role)) in paths.iter().zip(contract::ROLE_FLAGS) {
            let bundle = Bundle::parse(&read_bounded(Path::new(path), c.limits.manifest_bytes)?)?;
            bundle.validate(&c, &hash, role)?;
            bundles.push(bundle);
        }
        contract::validate_roles(&bundles)?;
        c.verify_partition_plan(&bundles)?;
        c.verify_calibration_role(&bundles[0])?;
        let instruments: Vec<Instrument> =
            serde_json::from_slice(&c.instruments.read(c.limits.manifest_bytes)?)?;
        let macro_rows: Vec<MacroRow> =
            serde_json::from_slice(&c.macro_series.read(c.limits.manifest_bytes)?)?;
        let work = PathBuf::from(flag(args, "--observed-work-dir")?);
        let out = PathBuf::from(flag(args, "--out-dir")?);
        require(
            work.is_absolute()
                && out.is_absolute()
                && work != out
                && !work.exists()
                && !out.exists(),
            "salidas absolutas nuevas y distintas requeridas",
        )?;
        require(
            !work.starts_with(&out) && !out.starts_with(&work),
            "salidas anidadas no admitidas",
        )?;
        std::fs::create_dir(&work)?;
        std::fs::create_dir(&out)?;
        let result: Result<Self> = (|| {
            // Sellar TODAS las fuentes de TODOS los roles antes del primer core.
            let mut sealed = Vec::new();
            for (i, bundle) in bundles.iter().cloned().enumerate() {
                sealed.push(seal_bundle(
                    bundle,
                    &c,
                    &work.join(format!("partition-{i}")),
                )?);
            }
            let mut samples = Vec::new();
            let mut histories = Vec::new();
            let mut diagnostics = Vec::new();
            // Replays en serie, estado aislado por particion y por epoca.
            for data in &sealed {
                let path = CorePath::new(&c, instruments.clone(), micro)?;
                let mut replay = Replay::new(&c, &data.bundle, path, macro_rows.clone())?;
                data.visit_merged(&c, |atom| replay.push(atom))?;
                replay.finish()?;
                diagnostics.push(json!({"accounting":replay.accounting,"effective_warmup_ms":replay.effective_warmup_ms,"frozen":replay.frozen,"coverage":replay.coverage.iter().map(|(k,v)|json!({"key":k,"span":v})).collect::<Vec<_>>()}));
                samples.push(replay.samples);
                histories.push(replay.har_history);
            }
            let embargoes =
                admit_partition_samples(&bundles, &mut samples, c.parameters.horizon_ms)?;
            let mut train = samples.remove(0);
            let early_stop = samples.remove(0);
            let selection = samples.remove(0);
            let test = samples.remove(0);
            purge_and_holdout(&mut train, &selection, &test)?;
            require(
                !train.is_empty()
                    && !early_stop.is_empty()
                    && !selection.is_empty()
                    && !test.is_empty(),
                "particion sin muestras admitidas",
            )?;
            let arrays = [
                arrays(&train),
                arrays(&early_stop),
                arrays(&selection),
                arrays(&test),
            ];
            let histories: BTreeMap<String, CausalHistory> =
                paths.iter().cloned().zip(histories).collect();
            let evidence = out.join("observed-admission.json");
            let mut receipt = OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&evidence)?;
            serde_json::to_writer_pretty(
                &mut receipt,
                &json!({"format":c.format,"capability":c.capability,"contract_sha256":hash,"contract":c,"bundles":bundles,"diagnostics":diagnostics,"samples":{"train":train,"early_stop":early_stop,"selection":selection,"test":test},"embargoes":embargoes,"har_histories":histories,"promotable":false}),
            )?;
            receipt.flush()?;
            receipt.sync_all()?;
            Ok(Self {
                partitions: paths.iter().cloned().zip(arrays).collect(),
                histories,
                version,
                out_dir: out.clone(),
                contract_sha256: hash,
                evidence,
            })
        })();
        if let Err(error) = &result {
            let mut rejection = OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(out.join("observed-rejected.json"))?;
            serde_json::to_writer_pretty(
                &mut rejection,
                &json!({"admitted":false,"reason":error.to_string()}),
            )?;
        }
        // Parametros ya cotejados; completar los ausentes antes del parser legado.
        if result.is_ok() {
            let p = &c.parameters;
            for (flag, value) in [
                ("--max-samples", p.max_attempts.to_string()),
                ("--horizon-ms", p.horizon_ms.to_string()),
                ("--stride-ms", p.stride_ms.to_string()),
                ("--calentamiento-ms", p.warmup_ms.to_string()),
                ("--trees", p.trees.to_string()),
                ("--lr", p.lr.to_string()),
                ("--depth", p.depth.to_string()),
                ("--min-child", p.min_child.to_string()),
                ("--lambda", p.lambda.to_string()),
                ("--patience", p.patience.to_string()),
                ("--gate-margin", p.gate_margin.to_string()),
            ] {
                if !args.iter().any(|a| a == flag) {
                    args.push(flag.into());
                    args.push(value);
                }
            }
        }
        result
    }
    pub fn input_format(&self) -> &'static str {
        self.version.format()
    }
    pub fn samples(&self, path: &str) -> Result<Arrays> {
        self.partitions
            .get(path)
            .cloned()
            .ok_or_else(|| bad("entrada no sellada entre los roles declarados"))
    }
    pub fn history(&self, path: &str) -> Result<&CausalHistory> {
        self.histories
            .get(path)
            .ok_or_else(|| bad("historial de particion no sellada"))
    }
    pub fn model_path(&self, symbol: &str) -> Result<String> {
        require(
            !symbol.contains(['/', '\\', ':']) && !symbol.is_empty(),
            "simbolo no utilizable como nombre",
        )?;
        Ok(self
            .out_dir
            .join(format!("{symbol}_VOL_CANDIDATE.json"))
            .to_string_lossy()
            .into_owned())
    }
    pub fn holdout_ledger(&self) -> String {
        self.out_dir
            .join("holdout_ledger.jsonl")
            .to_string_lossy()
            .into_owned()
    }
    pub fn bind_model(&self, path: &Path) -> Result<()> {
        let (bytes, sha256) = digest(path)?;
        let (evidence_bytes, evidence_sha256) = digest(&self.evidence)?;
        let mut receipt = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(path.with_extension("observed-manifest"))?;
        serde_json::to_writer_pretty(
            &mut receipt,
            &json!({"format":self.input_format(),"contract_sha256":self.contract_sha256,"model":Artifact{path:path.to_owned(),bytes,sha256},"admission":Artifact{path:self.evidence.clone(),bytes:evidence_bytes,sha256:evidence_sha256},"promotable":false}),
        )?;
        receipt.sync_all()
    }
}

pub fn capabilities() -> Result<String> {
    let (bytes, sha256) = digest(&std::env::current_exe()?)?;
    Ok(
        json!({"capabilities":[contract::CAPABILITY,contract::CAPABILITY_DEPTH_ANCHOR],"binary_bytes":bytes,"binary_sha256":sha256})
            .to_string(),
    )
}

#[cfg(test)]
mod history_tests {
    use super::*;
    use crate::observed_events::history::PriceMark;

    // Fixtures pequenos: se comprueba la entrega por rol, sin core ni archivos.
    fn mark(t: u64, run: &str) -> PriceMark {
        PriceMark {
            available_ms: t,
            mid: 100.0,
            symbol: "BTCUSDT".into(),
            run: run.into(),
            epoch: 0,
            generation: 1,
            segment: "fixture".into(),
            tgll_sha256: "a".repeat(64),
            row: t,
            ingest_seq: t,
            payload_sha256: "b".repeat(64),
        }
    }
    #[test]
    fn observed_session_history_is_bound_to_the_same_partition_as_samples() {
        let mut partitions = BTreeMap::new();
        let mut histories = BTreeMap::new();
        for (path, t) in [("train", 11), ("selection", 101), ("test", 201)] {
            partitions.insert(
                path.into(),
                Arrays {
                    feats: vec![vec![t as f32]],
                    labels: vec![1.0],
                    persist: vec![2.0],
                    ts: vec![t],
                },
            );
            let mut h = CausalHistory::new(1);
            h.record(mark(t, path));
            histories.insert(path.into(), h);
        }
        let session = ObservedSession {
            partitions,
            histories,
            version: ObservedVersion::V1,
            out_dir: "unused-fixture".into(),
            contract_sha256: "c".repeat(64),
            evidence: "unused-receipt".into(),
        };
        for path in ["train", "selection", "test"] {
            let samples = session.samples(path).unwrap();
            let marks = session
                .history(path)
                .unwrap()
                .through(samples.ts[0])
                .unwrap();
            assert_eq!(marks.len(), samples.ts.len());
            assert_eq!(marks[0].available_ms, samples.ts[0]);
            assert_eq!(marks[0].run, path);
        }
        assert!(session.history("unsealed").is_err());
        assert!(session.samples("unsealed").is_err());
    }
    #[test]
    fn observed_history_clock_regression_is_explicit_without_silent_sorting() {
        let mut h = CausalHistory::new(3);
        h.record(mark(1, "train"));
        h.record(mark(11, "train"));
        h.record(mark(2, "another-run"));
        assert_eq!(h.through(1).unwrap().len(), 1);
        assert!(
            h.through(2)
                .unwrap_err()
                .to_string()
                .contains("HAR_NO_VIABLE")
        );
    }
    #[test]
    fn observed_history_zero_budget_is_explicitly_nonviable() {
        let mut h = CausalHistory::new(0);
        h.record(mark(1, "train"));
        assert!(h.through(0).unwrap().is_empty());
        assert!(
            h.through(1)
                .unwrap_err()
                .to_string()
                .contains("HAR_NO_VIABLE")
        );
    }

    #[test]
    fn observed_four_paths_require_early_stop_and_reject_aliasing_paths() {
        let args = |items: &[&str]| items.iter().map(|v| v.to_string()).collect::<Vec<_>>();
        let complete = args(&[
            "--in",
            "train",
            "--early-stop-in",
            "early",
            "--val-in",
            "selection",
            "--test-in",
            "test",
        ]);
        assert_eq!(
            partition_paths(&complete).unwrap(),
            vec!["train", "early", "selection", "test"]
        );
        assert!(
            partition_paths(&args(&[
                "--in",
                "train",
                "--val-in",
                "selection",
                "--test-in",
                "test"
            ]))
            .is_err()
        );
        assert!(
            partition_paths(&args(&[
                "--in",
                "train",
                "--early-stop-in",
                "selection",
                "--val-in",
                "selection",
                "--test-in",
                "test"
            ]))
            .is_err()
        );
    }

    #[test]
    fn observed_four_histories_and_arrays_keep_early_stop_isolated() {
        let mut partitions = BTreeMap::new();
        let mut histories = BTreeMap::new();
        for (path, t) in [
            ("train", 11),
            ("early", 101),
            ("selection", 201),
            ("test", 301),
        ] {
            partitions.insert(
                path.into(),
                Arrays {
                    feats: vec![vec![t as f32]],
                    labels: vec![t as f64],
                    persist: vec![1.0],
                    ts: vec![t],
                },
            );
            let mut h = CausalHistory::new(1);
            h.record(mark(t, path));
            histories.insert(path.into(), h);
        }
        let session = ObservedSession {
            partitions,
            histories,
            version: ObservedVersion::V1,
            out_dir: "unused-fixture".into(),
            contract_sha256: "c".repeat(64),
            evidence: "unused-receipt".into(),
        };
        for path in ["train", "early", "selection", "test"] {
            let samples = session.samples(path).unwrap();
            let history = session
                .history(path)
                .unwrap()
                .through(samples.ts[0])
                .unwrap();
            assert_eq!(history.len(), 1);
            assert_eq!(history[0].run, path);
            assert_eq!(history[0].available_ms as f64, samples.labels[0]);
        }
        let mut detached = session.samples("early").unwrap();
        detached.labels[0] = -1.0;
        assert_eq!(session.samples("early").unwrap().labels, vec![101.0]);
        assert_eq!(session.samples("train").unwrap().labels, vec![11.0]);
    }
}
