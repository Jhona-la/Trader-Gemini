use super::{
    Atom, Event, Frozen, Replay, Spy, atom, bundle, config, delta, macros, scratch, snapshot,
    trade, write_json,
};
use crate::observed_events::contract::{CAPABILITY_DEPTH_ANCHOR, FORMAT_V2};
use serde_json::json;

struct Observation {
    visited: usize,
    credited: u64,
    error: Option<String>,
    frozen: Vec<Frozen>,
}

fn prefix_fixture(boot_after_eight: u64, suffix_payload: &str) -> Vec<Atom> {
    let mut rows = vec![
        atom(1, 1, Event::Snapshot(snapshot())),
        atom(2, 1, Event::Depth(delta(10, 10, 9))),
        atom(3, 1, Event::Trade(trade(1))),
        atom(4, 3, Event::Depth(delta(11, 11, 10))),
        atom(5, 3, Event::Trade(trade(2))),
        atom(6, 5, Event::Depth(delta(12, 12, 11))),
        atom(7, 5, Event::Trade(trade(3))),
        atom(8, 5, Event::Clock),
        atom(9, 7, Event::Depth(delta(13, 13, 12))),
        atom(10, 7, Event::Trade(trade(4))),
        atom(11, 9, Event::Depth(delta(14, 14, 13))),
        atom(12, 9, Event::Trade(trade(5))),
        atom(13, 11, Event::Depth(delta(15, 15, 14))),
        atom(14, 11, Event::Trade(trade(6))),
        atom(15, 13, Event::Depth(delta(16, 16, 15))),
        atom(16, 13, Event::Trade(trade(7))),
    ];
    for row in &mut rows {
        let origin = &mut row.origin;
        origin.mono = origin.recv * 1_000;
        origin.clock_unit_ns = Some(1_000);
        origin.clock_zero_ms = Some(0);
        origin.clock_name = Some("us-relativo-fixture".into());
        origin.clock_boot_seq = Some(if origin.seq <= 8 { 2 } else { boot_after_eight });
    }
    rows[9].origin.payload_sha256 = suffix_payload.repeat(64);
    rows
}

fn observe(rows: Vec<Atom>) -> Observation {
    let mut c = config();
    c.format = FORMAT_V2.into();
    c.capability = CAPABILITY_DEPTH_ANCHOR.into();
    let mut b = bundle();
    b.format = FORMAT_V2.into();
    b.capability = CAPABILITY_DEPTH_ANCHOR.into();
    let mut replay = Replay::new(&c, &b, Spy::default(), macros()).unwrap();
    let mut visited = 0;
    let mut error = None;
    for row in rows {
        visited += 1;
        if let Err(cause) = replay.push(row) {
            error = Some(cause.to_string());
            break;
        }
    }
    if error.is_none() {
        replay.finish().unwrap();
    } else {
        assert_eq!(
            replay.finish().unwrap_err().to_string(),
            "replay fallido no puede sellar muestras"
        );
    }
    Observation {
        visited,
        credited: replay.accounting.rows,
        error,
        frozen: replay.frozen,
    }
}

fn frozen_at(observation: &Observation, cut_seq: u64) -> &Frozen {
    observation
        .frozen
        .iter()
        .find(|row| row.cut_seq == cut_seq)
        .expect("el consumidor debe emitir Frozen en el corte acreditado")
}

#[test]
fn frozen_de_ocho_filas_no_cambia_si_rechaza_la_novena() {
    let mut reference_rows = prefix_fixture(2, "d");
    reference_rows.truncate(8);
    let reference = observe(reference_rows);
    assert!(reference.error.is_none());
    assert_eq!((reference.credited, reference.visited), (8, 8));
    let expected = frozen_at(&reference, 8);
    assert_eq!(expected.prefix_sha256.len(), 64);

    let rejected = observe(prefix_fixture(1, "d"));
    let rejected_mutated = observe(prefix_fixture(1, "e"));
    for observation in [&rejected, &rejected_mutated] {
        assert_eq!(
            observation.error.as_deref(),
            Some("regresion de generacion de reloj dentro del RUN")
        );
        assert_eq!((observation.credited, observation.visited), (8, 9));
        assert_eq!(frozen_at(observation, 8), expected);
        assert!(observation.frozen.iter().all(|row| row.cut_seq <= 8));
    }

    let positive = observe(prefix_fixture(2, "d"));
    let positive_mutated = observe(prefix_fixture(2, "e"));
    for observation in [&positive, &positive_mutated] {
        assert!(observation.error.is_none());
        assert_eq!((observation.credited, observation.visited), (16, 16));
        assert_eq!(frozen_at(observation, 8), expected);
    }
    let positive_end = frozen_at(&positive, 16);
    let mutated_end = frozen_at(&positive_mutated, 16);
    assert_ne!(positive_end.prefix_sha256, mutated_end.prefix_sha256);

    let evidence = |observation: &Observation| {
        json!({
            "credited": observation.credited,
            "visited": observation.visited,
            "error": observation.error,
            "frozen": observation.frozen,
        })
    };
    write_json(
        &scratch().join("prefijo-replay-fixture.json"),
        json!({
            "fixture": "atomos_observacionales_sinteticos_con_aggtrade",
            "consumer": "Replay::close_group/Frozen",
            "promotable": false,
            "reference_8": evidence(&reference),
            "rejected_9": evidence(&rejected),
            "rejected_9_with_mutated_10": evidence(&rejected_mutated),
            "positive_16": evidence(&positive),
            "positive_16_with_mutated_10": evidence(&positive_mutated),
        }),
    );
}
