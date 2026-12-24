use super::{Result, bad, require};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{
    collections::BTreeSet,
    fs::File,
    io::Read,
    path::{Path, PathBuf},
};

pub const CAPABILITY: &str = "observed-events-v1/snapshot_depth_l1/group-close/vol";
pub const CAPABILITY_DEPTH_ANCHOR: &str =
    "observed-events-v2/snapshot_depth_l1/group-close/vol/depth-anchor-v1";
pub const FORMAT_V1: &str = "observed-events-v1";
pub const FORMAT_V2: &str = "observed-events-v2";

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum ObservedVersion {
    V1,
    V2,
}

impl ObservedVersion {
    fn from_pair(format: &str, capability: &str) -> Option<Self> {
        match (format, capability) {
            (FORMAT_V1, CAPABILITY) => Some(Self::V1),
            (FORMAT_V2, CAPABILITY_DEPTH_ANCHOR) => Some(Self::V2),
            _ => None,
        }
    }

    pub(super) fn format(self) -> &'static str {
        match self {
            Self::V1 => FORMAT_V1,
            Self::V2 => FORMAT_V2,
        }
    }

    pub(super) fn spool_format(self) -> &'static str {
        match self {
            Self::V1 => "TGMEVT01",
            Self::V2 => "TGMEVT02",
        }
    }
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct Artifact {
    pub path: PathBuf,
    pub sha256: String,
    pub bytes: u64,
}

pub fn digest(path: &Path) -> Result<(u64, String)> {
    require(
        !path
            .to_string_lossy()
            .to_ascii_lowercase()
            .ends_with(".partial"),
        "archivo partial",
    )?;
    let mut file = File::open(path)?;
    let mut sha = Sha256::new();
    let mut bytes = 0u64;
    // Buffer de transporte; no es parametro del motor ni presupuesto del dataset.
    let mut buffer = [0u8; 8192];
    loop {
        let n = file.read(&mut buffer)?;
        if n == 0 {
            break;
        }
        bytes = bytes
            .checked_add(n as u64)
            .ok_or_else(|| bad("bytes desbordan"))?;
        sha.update(&buffer[..n]);
    }
    Ok((bytes, format!("{:x}", sha.finalize())))
}

impl Artifact {
    pub fn verify(&self) -> Result<()> {
        require(
            self.path.is_absolute(),
            "artefacto requiere ruta absoluta declarada",
        )?;
        require(
            self.sha256.len() == 64
                && self
                    .sha256
                    .bytes()
                    .all(|x| x.is_ascii_hexdigit() && !x.is_ascii_uppercase()),
            "SHA256 canonico requerido",
        )?;
        let (bytes, sha) = digest(&self.path)?;
        require(
            bytes == self.bytes && sha == self.sha256,
            "identidad/hash/unidad de artefacto discrepante",
        )
    }
    pub fn read(&self, limit: usize) -> Result<Vec<u8>> {
        self.verify()?;
        require(
            self.bytes <= limit as u64,
            "artefacto excede presupuesto de lectura",
        )?;
        let file = File::open(&self.path)?;
        let mut out = Vec::new();
        file.take(
            (limit as u64)
                .checked_add(1)
                .ok_or_else(|| bad("limite desborda"))?,
        )
        .read_to_end(&mut out)?;
        require(
            out.len() as u64 == self.bytes && format!("{:x}", Sha256::digest(&out)) == self.sha256,
            "artefacto cambio al leer",
        )?;
        Ok(out)
    }
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Limits {
    pub block_bytes: usize,
    pub line_bytes: usize,
    pub dictionary_bytes: usize,
    pub io_bytes: usize,
    pub zstd_window_log: u32,
    pub manifest_bytes: usize,
    pub frame_bytes: usize,
    pub spool_bytes: u64,
    pub sources: usize,
    pub levels: usize,
    pub pending_depth: usize,
    pub dedup: usize,
    pub price_points: usize,
    pub pending_labels: usize,
    pub samples: usize,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Parameters {
    pub horizon_ms: u64,
    pub stride_ms: u64,
    pub warmup_ms: u64,
    pub first_sample_ms: u64,
    pub max_attempts: usize,
    pub quote_ttl_ms: u64,
    pub trade_ttl_ms: u64,
    pub context_ttl_ms: u64,
    pub capital: f64,
    pub trees: usize,
    pub lr: f64,
    pub depth: u32,
    pub min_child: usize,
    pub lambda: f64,
    pub patience: usize,
    pub gate_margin: f64,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Instrument {
    pub symbol: String,
    pub step_size: f64,
    pub tick_size: f64,
    pub min_qty: f64,
    pub min_notional: f64,
    pub max_leverage: u32,
    pub maker_fee: f64,
    pub taker_fee: f64,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Evidence {
    pub role: String,
    pub command: String,
    pub output: Artifact,
    pub inputs: Vec<Artifact>,
}
impl Evidence {
    fn verify(&self, role: &str) -> Result<()> {
        require(
            self.role == role && !self.command.trim().is_empty() && !self.inputs.is_empty(),
            "evidencia sin rol/comando/entradas",
        )?;
        self.output.verify()?;
        for input in &self.inputs {
            input.verify()?;
        }
        Ok(())
    }
}
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct CalibratedParameters {
    pub parameters: Parameters,
    pub evidence: Evidence,
}
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct MeasuredLimits {
    pub limits: Limits,
    pub evidence: Evidence,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Contract {
    pub format: String,
    pub capability: String,
    pub quote_source: String,
    pub target: String,
    pub universe: Vec<String>,
    pub runs: Vec<String>,
    pub normalizer: Artifact,
    pub bridge: Artifact,
    pub binary: Artifact,
    pub calibration: Artifact,
    pub measurement: Artifact,
    pub calendar: Artifact,
    pub selection: Artifact,
    pub instruments: Artifact,
    pub macro_series: Artifact,
    pub required_context: Vec<String>,
    pub infrastructure_kinds: Vec<String>,
    pub parameters: Parameters,
    pub limits: Limits,
}

impl Contract {
    pub(super) fn version(&self) -> Result<ObservedVersion> {
        ObservedVersion::from_pair(&self.format, &self.capability)
            .ok_or_else(|| bad("contrato/capacidad/fuente no soportado"))
    }

    /// El entrenamiento real exige la memoria completa de la EMA del motor.
    /// Replay con EnginePath sintetico puede usar fixtures de reloj reducido.
    pub fn validate_training_warmup(&self) -> Result<()> {
        require(
            self.parameters.warmup_ms >= god_engine_core::stateful_engine::OBSERVED_WARMUP_MS,
            "warmup observado menor que la memoria completa del motor",
        )
    }

    pub fn validate(&self) -> Result<()> {
        self.version()?;
        require(
            self.quote_source == "snapshot_depth_l1",
            "contrato/capacidad/fuente no soportado",
        )?;
        require(
            !self.runs.is_empty()
                && !self.universe.is_empty()
                && self.universe.contains(&self.target),
            "RUN/universo/target ausentes",
        )?;
        for values in [&self.runs, &self.universe, &self.required_context] {
            require(
                values.iter().collect::<BTreeSet<_>>().len() == values.len(),
                "identidades repetidas en contrato",
            )?;
        }
        require(
            self.required_context
                .iter()
                .all(|s| matches!(s.as_str(), "FTMUSDT" | "WAVESUSDT")),
            "contexto no soportado",
        )?;
        require(
            !matches!(self.target.as_str(), "FTMUSDT" | "WAVESUSDT"),
            "contexto no es mercado operable",
        )?;
        let p = &self.parameters;
        let l = &self.limits;
        require(
            p.horizon_ms > 0
                && p.stride_ms > 0
                && p.warmup_ms > 0
                && p.max_attempts > 0
                && p.quote_ttl_ms > 0
                && p.trade_ttl_ms > 0
                && p.context_ttl_ms > 0,
            "politica temporal ausente",
        )?;
        require(
            p.capital.is_finite()
                && p.capital > 0.0
                && p.lr.is_finite()
                && p.lr > 0.0
                && p.lambda.is_finite()
                && p.lambda >= 0.0
                && p.gate_margin.is_finite()
                && p.gate_margin >= 0.0
                && p.trees > 0
                && p.depth > 0
                && p.min_child > 0
                && p.patience > 0,
            "parametros no admisibles",
        )?;
        require(
            [
                l.block_bytes,
                l.line_bytes,
                l.dictionary_bytes,
                l.io_bytes,
                l.manifest_bytes,
                l.frame_bytes,
                l.sources,
                l.levels,
                l.pending_depth,
                l.dedup,
                l.price_points,
                l.pending_labels,
                l.samples,
            ]
            .iter()
            .all(|v| *v > 0)
                && l.spool_bytes > 0
                && l.zstd_window_log > 0,
            "presupuesto no medido/ausente",
        )
    }
    pub fn verify_dependencies(&self) -> Result<()> {
        self.validate()?;
        self.verify_parameter_artifacts()?;
        for a in [
            &self.normalizer,
            &self.bridge,
            &self.binary,
            &self.calibration,
            &self.measurement,
            &self.calendar,
            &self.selection,
            &self.instruments,
            &self.macro_series,
        ] {
            a.verify()?;
        }
        let (_, executable_sha) = digest(&std::env::current_exe()?)?;
        require(
            executable_sha == self.binary.sha256,
            "binario sin identidad/capacidad fijada",
        )
    }
    pub fn verify_parameter_artifacts(&self) -> Result<()> {
        let parameters: CalibratedParameters =
            serde_json::from_slice(&self.calibration.read(self.limits.manifest_bytes)?)?;
        let limits: MeasuredLimits =
            serde_json::from_slice(&self.measurement.read(self.limits.manifest_bytes)?)?;
        parameters.evidence.verify("train")?;
        limits.evidence.verify("measurement")?;
        require(
            serde_json::to_value(parameters.parameters)? == serde_json::to_value(&self.parameters)?,
            "parametros discrepan de calibracion train",
        )?;
        require(
            serde_json::to_value(limits.limits)? == serde_json::to_value(&self.limits)?,
            "limites discrepan de medicion congelada",
        )?;
        let calendar: serde_json::Value =
            serde_json::from_slice(&self.calendar.read(self.limits.manifest_bytes)?)?;
        require(
            calendar["first_sample_ms"].as_u64() == Some(self.parameters.first_sample_ms)
                && calendar["stride_ms"].as_u64() == Some(self.parameters.stride_ms),
            "calendario discrepa del contrato",
        )
    }
    pub fn verify_calibration_role(&self, train: &Bundle) -> Result<()> {
        let calibrated: CalibratedParameters =
            serde_json::from_slice(&self.calibration.read(self.limits.manifest_bytes)?)?;
        validate_calibration_inputs(train, &calibrated.evidence.inputs)
    }
    /// El calendario sellado fija la alternativa v4 y el corte interno de train.
    pub fn verify_partition_plan(&self, bundles: &[Bundle]) -> Result<()> {
        let calendar: serde_json::Value =
            serde_json::from_slice(&self.calendar.read(self.limits.manifest_bytes)?)?;
        let pin: PartitionPlan = serde_json::from_value(
            calendar
                .get("partition_plan")
                .cloned()
                .ok_or_else(|| bad("calendario sin partition_plan sellado"))?,
        )?;
        let plan: serde_json::Value =
            serde_json::from_slice(&pin.partitions_v4.read(self.limits.manifest_bytes)?)?;
        validate_partition_plan(self, bundles, &pin, &plan)
    }
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum Role {
    #[serde(alias = "train_ajuste")]
    Train,
    #[serde(alias = "train_early_stop")]
    EarlyStop,
    Selection,
    Test,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Source {
    pub run: String,
    pub segment: String,
    pub hour_ms: u64,
    pub tgll: Artifact,
    pub manifest: Artifact,
    pub receipt: Artifact,
    pub run_manifest: Artifact,
    pub gzip: Option<Artifact>,
    pub clock: Option<Artifact>,
    pub raw_sha256: String,
    pub raw_bytes: u64,
    pub rows: u64,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Bundle {
    pub format: String,
    pub capability: String,
    pub role: Role,
    pub contract_sha256: String,
    pub symbol: String,
    pub score_start_ms: u64,
    pub score_end_ms: u64,
    pub sources: Vec<Source>,
}

impl Bundle {
    pub fn parse(bytes: &[u8]) -> Result<Self> {
        let (version, body) = if let Some(body) = bytes.strip_prefix(b"TGMOBS01\n") {
            (ObservedVersion::V1, body)
        } else if let Some(body) = bytes.strip_prefix(b"TGMOBS02\n") {
            (ObservedVersion::V2, body)
        } else {
            return Err(bad("bundle sin TGMOBS01/TGMOBS02/version soportada"));
        };
        let value: Self = serde_json::from_slice(body)?;
        require(
            ObservedVersion::from_pair(&value.format, &value.capability) == Some(version),
            "bundle incompatible",
        )?;
        Ok(value)
    }

    pub(super) fn version_for(&self, c: &Contract) -> Result<ObservedVersion> {
        let version = c.version()?;
        require(
            ObservedVersion::from_pair(&self.format, &self.capability) == Some(version),
            "bundle incompatible con contrato",
        )?;
        Ok(version)
    }

    pub fn validate(&self, c: &Contract, hash: &str, role: Role) -> Result<()> {
        self.version_for(c)?;
        require(
            self.role == role && self.contract_sha256 == hash && self.symbol == c.target,
            "roles/contrato/simbolo discrepantes",
        )?;
        require(
            self.score_start_ms < self.score_end_ms
                && !self.sources.is_empty()
                && self.sources.len() <= c.limits.sources,
            "particion/presupuesto de fuentes invalido",
        )?;
        require(
            self.sources
                .iter()
                .all(|s| c.runs.contains(&s.run) && !s.segment.is_empty()),
            "RUN/segmento no declarado",
        )
    }
}

/// Extension v3.3: el encuadre, los campos Bundle y los roles previos no cambian.
pub const ROLE_FLAGS: [(&str, Role); 4] = [
    ("--in", Role::Train),
    ("--early-stop-in", Role::EarlyStop),
    ("--val-in", Role::Selection),
    ("--test-in", Role::Test),
];

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct PartitionPlan {
    pub partitions_v4: Artifact,
    pub alternative: String,
    pub early_stop_start_ms: u64,
}

pub fn validate_calibration_inputs(train: &Bundle, inputs: &[Artifact]) -> Result<()> {
    require(
        train.role == Role::Train
            && !inputs.is_empty()
            && inputs.iter().all(|input| {
                train.sources.iter().any(|source| {
                    source.tgll.sha256 == input.sha256 && source.tgll.bytes == input.bytes
                })
            }),
        "calibracion contiene entradas ajenas a train_ajuste",
    )
}

pub fn validate_roles(bundles: &[Bundle]) -> Result<()> {
    require(
        bundles.len() == ROLE_FLAGS.len()
            && bundles
                .iter()
                .zip(ROLE_FLAGS)
                .all(|(bundle, (_, role))| bundle.role == role),
        "roles obligatorios train/early_stop/selection/test",
    )?;
    require(
        bundles.iter().all(|b| b.score_start_ms < b.score_end_ms)
            && bundles
                .windows(2)
                .all(|pair| pair[0].score_end_ms <= pair[1].score_start_ms),
        "holdout no posterior o particiones solapadas",
    )?;
    let mut segments = BTreeSet::new();
    let mut hashes = BTreeSet::new();
    // D9b: un RUN puede cruzar roles; la fuente y la separacion temporal no.
    for b in bundles {
        for s in &b.sources {
            require(
                segments.insert((&s.run, &s.segment)) && hashes.insert(&s.tgll.sha256),
                "fuente repetida entre roles",
            )?;
        }
    }
    Ok(())
}

pub fn validate_partition_plan(
    c: &Contract,
    bundles: &[Bundle],
    pin: &PartitionPlan,
    plan: &serde_json::Value,
) -> Result<()> {
    validate_roles(bundles)?;
    require(
        plan["horizonte_ms"].as_u64() == Some(c.parameters.horizon_ms)
            && plan["embargo_ms"].as_u64() == Some(c.parameters.horizon_ms),
        "horizonte/embargo discrepan de particiones v4",
    )?;
    let alternative = plan["alternativas"]
        .get(&pin.alternative)
        .ok_or_else(|| bad("alternativa v4 ausente"))?;
    let edge = |role: &str, key: &str| {
        alternative[role][key]
            .as_u64()
            .ok_or_else(|| bad("frontera v4 ausente"))
    };
    require(
        bundles[0].score_start_ms == edge("train", "inicio_ms")?
            && bundles[0].score_end_ms == pin.early_stop_start_ms
            && bundles[1].score_start_ms == pin.early_stop_start_ms
            && bundles[1].score_end_ms == edge("train", "fin_ms")?
            && bundles[2].score_start_ms == edge("seleccion", "inicio_ms")?
            && bundles[2].score_end_ms == edge("seleccion", "fin_ms")?
            && bundles[3].score_start_ms == edge("prueba_final", "inicio_ms")?
            && bundles[3].score_end_ms == edge("prueba_final", "fin_ms")?,
        "bundles discrepan de las fronteras v4 o del split interno sellado",
    )?;
    require(
        bundles[1].score_end_ms == bundles[2].score_start_ms
            && bundles[2].score_end_ms == bundles[3].score_start_ms,
        "fronteras exteriores v4 no contiguas",
    )
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum InputSpec {
    LegacyTicks,
    ObservedEventsV1,
    ObservedEventsV2,
}

impl InputSpec {
    pub(super) fn observed_version(self) -> Option<ObservedVersion> {
        match self {
            Self::LegacyTicks => None,
            Self::ObservedEventsV1 => Some(ObservedVersion::V1),
            Self::ObservedEventsV2 => Some(ObservedVersion::V2),
        }
    }
}

pub fn input_spec(args: &[String]) -> Result<InputSpec> {
    require(
        !args.iter().any(|a| a.starts_with("--input-format=")),
        "selector requiere forma --input-format VALOR",
    )?;
    let flags: Vec<_> = args
        .iter()
        .enumerate()
        .filter(|(_, a)| a.as_str() == "--input-format")
        .collect();
    require(flags.len() <= 1, "input-format repetido")?;
    match flags.first() {
        None => {
            require(
                !args
                    .iter()
                    .any(|a| a == "--observed-contract" || a == "--observed-work-dir"),
                "contrato observado sin selector",
            )?;
            Ok(InputSpec::LegacyTicks)
        }
        Some((i, _)) => match args.get(*i + 1).map(String::as_str) {
            Some("legacy-ticks") => {
                require(
                    !args
                        .iter()
                        .any(|a| a == "--observed-contract" || a == "--observed-work-dir"),
                    "opciones observadas en modo legado",
                )?;
                Ok(InputSpec::LegacyTicks)
            }
            Some(FORMAT_V1) => Ok(InputSpec::ObservedEventsV1),
            Some(FORMAT_V2) => Ok(InputSpec::ObservedEventsV2),
            _ => Err(bad("input-format desconocido/ausente")),
        },
    }
}

pub fn observed_cli(args: &[String], c: &Contract) -> Result<()> {
    require(
        args.get(1).is_some_and(|s| s == &c.target),
        "simbolo CLI discrepa del contrato",
    )?;
    let value_flags = [
        "--input-format",
        "--in",
        "--early-stop-in",
        "--val-in",
        "--test-in",
        "--label",
        "--observed-contract",
        "--observed-work-dir",
        "--manifest-budget-bytes",
        "--out-dir",
        "--max-samples",
        "--horizon-ms",
        "--stride-ms",
        "--calentamiento-ms",
        "--trees",
        "--lr",
        "--depth",
        "--min-child",
        "--lambda",
        "--patience",
        "--gate-margin",
    ];
    let mut seen = BTreeSet::new();
    let mut i = 2;
    while i < args.len() {
        require(
            value_flags.contains(&args[i].as_str()) && seen.insert(args[i].as_str()),
            "flag no soportado o repetido; promocion observada prohibida",
        )?;
        require(
            args.get(i + 1)
                .is_some_and(|v| !v.is_empty() && !v.starts_with('-')),
            "flag sin valor",
        )?;
        i += 2;
    }
    let get = |name: &str| {
        args.iter()
            .position(|a| a == name)
            .and_then(|i| args.get(i + 1))
    };
    for required in [
        "--in",
        "--early-stop-in",
        "--val-in",
        "--test-in",
        "--label",
        "--observed-contract",
        "--observed-work-dir",
        "--out-dir",
    ] {
        require(
            get(required).is_some(),
            "flag observado obligatorio ausente",
        )?;
    }
    require(
        get("--label").map(String::as_str) == Some("vol"),
        "solo label vol tiene contrato observado",
    )?;
    let p = &c.parameters;
    for (flag, expected) in [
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
        if let Some(actual) = get(flag) {
            require(actual == &expected, "CLI discrepa de calibracion congelada")?;
        }
    }
    Ok(())
}
