"""Tests for windowing, leakage-safe splitting, normalization, PyTorch models, training, and ONNX."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from app.edge.benchmarking import benchmark_fp32_vs_int8
from app.edge.onnx_export import export_model_to_onnx
from app.edge.quantization import quantize_onnx_int8
from app.data.datasets.data_module import NILMDataModule
from app.data.datasets.exporter import export_window_split
from app.data.preprocessing.normalization import NILMNormalizer
from app.data.preprocessing.windowing import create_windows_from_dataframe, split_dataframe_leakage_safe
from app.data.synthetic.household_generator import generate_household_timeline
from app.models.autoencoder import AutoencoderEnhancedCNN1D
from app.models.cnn1d import NILMCNN1D
from app.training.evaluator import evaluate_nilm_model
from app.training.trainer import train_nilm_model


def test_leakage_safe_splitting_and_windowing() -> None:
    frames = [
        generate_household_timeline(household_id=f"hh_{i}", duration_seconds=1800, sampling_seconds=6, seed=i).dataframe
        for i in range(4)
    ]
    df = pd.concat(frames, ignore_index=True)
    splits = split_dataframe_leakage_safe(df)
    train_hh = set(splits["train"]["household_id"].unique())
    val_hh = set(splits["validation"]["household_id"].unique())
    test_hh = set(splits["test"]["household_id"].unique())
    assert train_hh.isdisjoint(val_hh)
    assert train_hh.isdisjoint(test_hh)
    assert val_hh.isdisjoint(test_hh)

    # Single household chronological split with gap
    single = frames[0]
    s_splits = split_dataframe_leakage_safe(single, gap_samples=59)
    assert pd.to_datetime(s_splits["train"]["timestamp"]).max() < pd.to_datetime(s_splits["validation"]["timestamp"]).min()
    assert pd.to_datetime(s_splits["validation"]["timestamp"]).max() < pd.to_datetime(s_splits["test"]["timestamp"]).min()

    apps = ["refrigerator", "electric_kettle"]
    x59, y59, m59 = create_windows_from_dataframe(single, apps, window_length=59, stride=10, mode="seq2seq")
    assert x59.shape[1:] == (1, 59)
    assert y59.shape[1:] == (2, 59)
    assert len(m59) == len(x59)

    x_pt, y_pt, _ = create_windows_from_dataframe(single, apps, window_length=99, stride=10, mode="seq2point")
    assert x_pt.shape[1:] == (1, 99)
    assert y_pt.shape[1:] == (2,)


def test_normalization_and_inverse_transform() -> None:
    x = np.array([[[0.0, 100.0, 200.0]]], dtype=np.float32)
    y = np.array([[[0.0, 50.0, 100.0], [10.0, 20.0, 30.0]]], dtype=np.float32)

    for method in ("minmax", "zscore"):
        norm = NILMNormalizer(method=method).fit(x, y)
        y_n = norm.transform_y(y)
        y_rec = norm.inverse_transform_y(y_n)
        assert np.allclose(y, y_rec, atol=1e-4)


def test_models_training_evaluation_and_onnx(tmp_path: Path) -> None:
    apps = ["refrigerator", "electric_kettle", "ceiling_fan"]
    gen = generate_household_timeline(
        household_id="hh_ml",
        profile_name="small",
        appliances=apps,
        duration_seconds=7200,
        sampling_seconds=6,
        seed=42,
    )
    splits = split_dataframe_leakage_safe(gen.dataframe, gap_samples=59)

    win_root = tmp_path / "windows"
    raw = {}
    for sp_name, sp_df in splits.items():
        raw[sp_name] = create_windows_from_dataframe(sp_df, apps, window_length=59, stride=5, mode="seq2seq")

    x_tr, y_tr, m_tr = raw["train"]
    norm = NILMNormalizer("minmax").fit(x_tr, y_tr)
    for sp_name in ("train", "validation", "test"):
        xr, yr, mr = raw[sp_name]
        export_window_split(win_root / sp_name, norm.transform_x(xr), norm.transform_y(yr), apps, mr)

    dm = NILMDataModule(win_root, batch_size=8)
    dm.setup()

    # Forward pass check for both CNN1D and AutoencoderEnhancedCNN1D
    bx, by = next(iter(dm.train_dataloader()))
    assert bx.shape[1:] == (1, 59)
    assert by.shape[1:] == (3, 59)

    ae_model = AutoencoderEnhancedCNN1D(num_appliances=3, window_length=59)
    assert ae_model(bx).shape == by.shape

    cnn = NILMCNN1D(num_appliances=3, window_length=59)
    ckpt = tmp_path / "cnn.pt"
    t_res = train_nilm_model(
        cnn,
        dm.train_dataloader(),
        dm.val_dataloader(),
        apps,
        ckpt,
        epochs=3,
        learning_rate=1e-3,
    )
    assert t_res.epochs_completed >= 1
    assert ckpt.exists()

    eval_res = evaluate_nilm_model(
        cnn,
        dm.test_dataloader(),
        norm,
        apps,
        train_loader=dm.train_dataloader(),
        report_dir=tmp_path / "reports",
        model_id="test_cnn",
        train_losses=t_res.train_losses,
        val_losses=t_res.val_losses,
    )
    assert "overall" in eval_res["metrics"]
    assert eval_res["baseline_comparison"]["evaluated"] is True

    # ONNX export, INT8 quantization, benchmark
    fp32_onnx = tmp_path / "model_fp32.onnx"
    int8_onnx = tmp_path / "model_int8.onnx"
    meta = export_model_to_onnx(ckpt, fp32_onnx)
    assert meta["pytorch_vs_onnx_max_abs_diff"] < 1e-4

    q_info = quantize_onnx_int8(fp32_onnx, int8_onnx, calibration_samples=norm.transform_x(x_tr))
    assert int8_onnx.exists()
    assert q_info["int8_size_kb"] > 0

    x_te_r, y_te_r, _ = raw["test"]
    bench = benchmark_fp32_vs_int8(
        fp32_onnx,
        int8_onnx,
        norm.transform_x(x_te_r),
        Y_test_watts=y_te_r,
        normalizer=norm,
        appliance_names=apps,
        runs=5,
    )
    assert "accuracy_comparison" in bench
