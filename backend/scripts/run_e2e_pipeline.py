"""End-to-end NEURAWATT pipeline validation script.

Generates synthetic households -> validates -> processes & windows -> trains 1D-CNN ->
evaluates on held-out test household -> exports ONNX FP32 & INT8 -> benchmarks -> runs inference.
"""

from __future__ import annotations

import json
from pathlib import Path

from app.core.config import get_settings
from app.core.logging import setup_logging
from app.edge.benchmarking import benchmark_fp32_vs_int8
from app.edge.onnx_export import export_model_to_onnx
from app.edge.quantization import quantize_onnx_int8
from app.data.datasets.data_module import NILMDataModule
from app.data.preprocessing.normalization import NILMNormalizer
from app.database.session import SessionLocal, init_db
from app.services.dataset_service import generate_and_register_synthetic_dataset, process_and_window_dataset
from app.services.inference_service import run_disaggregation_inference
from app.services.training_service import train_and_register_model


def main() -> None:
    setup_logging("INFO")
    settings = get_settings()
    settings.ensure_directories()
    init_db()

    db = SessionLocal()
    try:
        print("1. Generating synthetic NILM dataset (3 households, 4h each, 6s sampling)...")
        gen_res = generate_and_register_synthetic_dataset(
            db=db,
            name="neurawatt_e2e_demo",
            household_profile="small",
            scenario_type="household_profile",
            household_count=3,
            duration_seconds=14400,
            sampling_seconds=6,
            noise_level="low",
            seed=42,
        )
        dataset_id = gen_res["dataset_id"]
        print(f"   Dataset ID: {dataset_id} | Samples: {gen_res['sample_count']} | Appliances: {gen_res['appliances']}")

        print("2. Processing, cleaning, splitting (household-level), windowing, and normalizing...")
        proc_res = process_and_window_dataset(
            db=db,
            dataset_id=dataset_id,
            sampling_seconds=6,
            window_length=99,
            stride=10,
            normalization_method="minmax",
            mode="seq2seq",
            seed=42,
        )
        print(f"   Split sizes: {proc_res['split_sizes']}")

        print("3. Training 1D-CNN regression model (10 epochs)...")
        train_res = train_and_register_model(
            db=db,
            dataset_id=dataset_id,
            architecture="cnn1d",
            model_name="neurawatt_e2e_cnn1d",
            epochs=10,
            batch_size=16,
            learning_rate=0.001,
            seed=42,
        )
        model_id = train_res["model_id"]
        print(f"   Model ID: {model_id} | Epochs: {train_res['epochs_completed']} | Best val loss: {train_res['best_val_loss']}")

        eval_overall = train_res["evaluation"]["metrics"]["overall"]
        baseline_overall = train_res["evaluation"]["baseline_comparison"].get("overall")
        print(f"   Test Overall Metrics (Watts): {json.dumps(eval_overall)}")
        print(f"   Non-AI Baseline (Watts):      {json.dumps(baseline_overall)}")

        print("4. Exporting to ONNX (FP32) and quantizing to INT8...")
        ckpt_path = Path(train_res["output_path"])
        fp32_path = settings.exported_models_path / f"{model_id}_fp32.onnx"
        int8_path = settings.exported_models_path / f"{model_id}_int8.onnx"
        onnx_meta = export_model_to_onnx(ckpt_path, fp32_path)
        quant_info = quantize_onnx_int8(fp32_path, int8_path)
        print(f"   ONNX FP32 vs PyTorch max abs diff: {onnx_meta['pytorch_vs_onnx_max_abs_diff']}")
        print(f"   Quantization: {json.dumps(quant_info)}")

        dm = NILMDataModule(Path(proc_res["windows_dir"]), batch_size=32)
        dm.setup()
        test_loader = dm.test_dataloader()
        normalizer = NILMNormalizer.load(Path(proc_res["normalizer_path"]))
        x_test_norm = test_loader.dataset.X.numpy()
        y_test_watts = normalizer.inverse_transform_y(test_loader.dataset.Y.numpy())

        bench = benchmark_fp32_vs_int8(
            fp32_path,
            int8_path,
            x_test_norm,
            Y_test_watts=y_test_watts,
            normalizer=normalizer,
            appliance_names=dm.appliance_names,
            runs=15,
        )
        print(f"   Edge Benchmark: {json.dumps(bench, indent=2)}")

        print("5. Running sample disaggregation inference...")
        sample_agg = [140.0] * 50 + [1750.0] * 25 + [145.0] * 45
        inf_res = run_disaggregation_inference(
            db=db,
            aggregate_power_watts=sample_agg,
            sampling_rate_hz=1.0 / 6.0,
            model_id=model_id,
        )
        print(f"   Inference status: {inf_res['status']} | Total kWh: {inf_res['total_energy_kwh']}")
        print(f"   Appliance Summary: {json.dumps(inf_res['appliance_summary'])}")
    finally:
        db.close()


if __name__ == "__main__":
    main()
