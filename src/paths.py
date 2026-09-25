"""Canonical filesystem layout for the active denoiser-routing study."""
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[1]
REPO_DIR = PROJECT_DIR.parent
SRC_DIR = PROJECT_DIR / "src"
NOTEBOOKS_DIR = PROJECT_DIR / "notebooks"
DOCS_DIR = PROJECT_DIR / "docs"
DATA_DIR = PROJECT_DIR / "data"

ARTIFACTS_DIR = PROJECT_DIR / "artifacts"
BENCHMARK_DIR = ARTIFACTS_DIR / "benchmark"
FINGERPRINT_DIR = ARTIFACTS_DIR / "fingerprints"
BENCHMARK_FILE = BENCHMARK_DIR / "res_uniform.pkl"
FINGERPRINT_TABLE_FILE = FINGERPRINT_DIR / "denoiser_fp_strict93.csv"
FINGERPRINT_RAW_FILE = FINGERPRINT_DIR / "denoiser_fp_strict93_raw.pkl"
FINGERPRINT_RAW_CSV_FILE = FINGERPRINT_DIR / "denoiser_fp_strict93_raw.csv.gz"

RESULTS_DIR = PROJECT_DIR / "results"
BILINEAR_RESULTS_DIR = RESULTS_DIR / "bilinear"
KNN_RESULTS_DIR = RESULTS_DIR / "knn"
PAPER_RESULTS_DIR = RESULTS_DIR / "paper_final"
SIDD_RESULTS_DIR = RESULTS_DIR / "sidd"
NEW_NOISE_CLASSICAL_RESULTS_DIR = RESULTS_DIR / "new_noise_classical"
BILINEAR_RESULTS_FILE = BILINEAR_RESULTS_DIR / "noise_denoiser_compatibility_results.pkl"
KNN_RESULTS_FILE = KNN_RESULTS_DIR / "noise_denoiser_knn_results.pkl"

RUNTIME_DIR = PROJECT_DIR / "runtime"
CACHE_UNIFORM_DIR = RUNTIME_DIR / "cache_uniform"
CACHE_DOMAINS_DIR = RUNTIME_DIR / "cache_domains"
CACHE_DENOISER_FP_DIR = RUNTIME_DIR / "cache_denoiser_fp_strict"
PAPER_CACHE_DIR = RUNTIME_DIR / "paper_final_cache"
SIDD_CACHE_DIR = RUNTIME_DIR / "sidd_cache"
NEW_NOISE_CLASSICAL_CACHE_DIR = RUNTIME_DIR / "new_noise_classical_cache"
LOG_DIR = RUNTIME_DIR / "logs"

SPECIALIST_CKPT_DIR = REPO_DIR / "specialist_checkpoints"
SIDD_SMALL_DIR = REPO_DIR / "data" / "SIDD_Small_sRGB_Only" / "Data"
SIDD_VALIDATION_DIR = REPO_DIR / "data" / "SIDD_Validation_sRGB"


def ensure_layout() -> None:
    """Create writable output directories without touching existing artifacts."""
    for directory in (
        BENCHMARK_DIR,
        FINGERPRINT_DIR,
        BILINEAR_RESULTS_DIR,
        KNN_RESULTS_DIR,
        PAPER_RESULTS_DIR,
        SIDD_RESULTS_DIR,
        NEW_NOISE_CLASSICAL_RESULTS_DIR,
        CACHE_UNIFORM_DIR,
        CACHE_DOMAINS_DIR,
        CACHE_DENOISER_FP_DIR,
        PAPER_CACHE_DIR,
        SIDD_CACHE_DIR,
        NEW_NOISE_CLASSICAL_CACHE_DIR,
        LOG_DIR,
    ):
        directory.mkdir(parents=True, exist_ok=True)
