"""
Tugas P10B: Deteksi Fraud Transaksi Kartu (MLP from Scratch)
Mata Kuliah : MITI.302 Machine Learning (TI-25)
Nama        : Dinda Nurhaliza Siregar
NIM         : 251552010017

Konfigurasi Lembar Parameter:
- Hidden layer     : 8 (1 hidden layer, 8 neuron)
- Aktivasi hidden  : sigmoid
- Aktivasi output  : sigmoid
- Learning rate    : 0.03
- Momentum (beta)  : 0.7 (pembanding: beta = 0.0)
"""

import os
import json
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
    average_precision_score,
    precision_recall_curve,
)

# ==========================================================
# Konfigurasi Parameter Mahasiswa (NIM 251552010017)
# ==========================================================
NIM = "251552010017"
NAMA = "Dinda Nurhaliza Siregar"
HIDDEN_DIMS = [8]
HIDDEN_ACTIVATION = "sigmoid"
OUTPUT_ACTIVATION = "sigmoid"
LEARNING_RATE = 0.03
MOMENTUM_BETA = 0.7
BATCH_SIZE = 64
MAX_EPOCHS = 100
EARLY_STOP_PATIENCE = 10
RANDOM_SEED = 42


def sigmoid(z: np.ndarray) -> np.ndarray:
    """Fungsi aktivasi sigmoid dengan clipping untuk stabilitas numerik."""
    z_clipped = np.clip(z, -500.0, 500.0)
    return 1.0 / (1.0 + np.exp(-z_clipped))


class MLPFromScratch:
    """
    Multi-Layer Perceptron (MLP) yang ditulis dari nol menggunakan NumPy.
    Mendukung inisialisasi Xavier, weighted Binary Cross-Entropy loss,
    backpropagation, dan optimizer SGD dengan momentum.
    """

    def __init__(self, layer_dims, lr=0.03, beta=0.7, seed=42):
        self.layer_dims = list(layer_dims)
        self.lr = lr
        self.beta = beta
        rng = np.random.default_rng(seed)

        self.W = []
        self.b = []
        self.vW = []
        self.vb = []

        # Inisialisasi Xavier (Glorot Uniform) untuk aktivasi sigmoid
        for n_in, n_out in zip(self.layer_dims[:-1], self.layer_dims[1:]):
            limit = np.sqrt(6.0 / (n_in + n_out))
            W_l = rng.uniform(-limit, limit, size=(n_in, n_out))
            b_l = np.zeros((1, n_out))
            self.W.append(W_l)
            self.b.append(b_l)
            self.vW.append(np.zeros_like(W_l))
            self.vb.append(np.zeros_like(b_l))

    def forward(self, X: np.ndarray):
        """Forward pass: mengembalikan daftar aktivasi setiap layer (termasuk input)."""
        activations = [X]
        A = X
        for W_l, b_l in zip(self.W, self.b):
            Z = A @ W_l + b_l
            A = sigmoid(Z)
            activations.append(A)
        return activations

    def compute_loss(self, y_true: np.ndarray, y_pred: np.ndarray, w_pos=1.0, w_neg=1.0) -> float:
        """Weighted Binary Cross-Entropy (BCE) loss."""
        eps = 1e-12
        p = np.clip(y_pred, eps, 1.0 - eps)
        loss = -(w_pos * y_true * np.log(p) + w_neg * (1.0 - y_true) * np.log(1.0 - p))
        return float(np.mean(loss))

    def backward(self, activations, y_true: np.ndarray, w_pos=1.0, w_neg=1.0):
        """
        Backpropagation untuk weighted BCE + sigmoid output + sigmoid hidden layers.
        Turunan dL/dz pada layer output:
            dZ_out = (w_pos * y * (y_hat - 1) + w_neg * (1 - y) * y_hat) / N
        """
        N = y_true.shape[0]
        L = len(self.W)
        gW = [None] * L
        gb = [None] * L

        y_hat = activations[-1]
        dZ = (w_pos * y_true * (y_hat - 1.0) + w_neg * (1.0 - y_true) * y_hat) / N

        for l in reversed(range(L)):
            A_prev = activations[l]
            gW[l] = A_prev.T @ dZ
            gb[l] = np.sum(dZ, axis=0, keepdims=True)
            if l > 0:
                dA_prev = dZ @ self.W[l].T
                dZ = dA_prev * A_prev * (1.0 - A_prev)

        return gW, gb

    def step(self, gW, gb):
        """
        Update SGD dengan momentum (sesuai slide Pertemuan 11):
            v <- beta * v + g
            theta <- theta - eta * v
        """
        for l in range(len(self.W)):
            self.vW[l] = self.beta * self.vW[l] + gW[l]
            self.vb[l] = self.beta * self.vb[l] + gb[l]
            self.W[l] -= self.lr * self.vW[l]
            self.b[l] -= self.lr * self.vb[l]

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self.forward(X)[-1].ravel()

    def copy_weights(self):
        return ([w.copy() for w in self.W], [b.copy() for b in self.b])

    def load_weights(self, weights):
        self.W = [w.copy() for w in weights[0]]
        self.b = [b.copy() for b in weights[1]]


def run_gradient_check(seed: int = 42, eps: float = 1e-6) -> float:
    """
    Uji kebenaran backpropagation dengan finite-difference gradient checking
    pada jaringan kecil [3, 4, 1]. Selisih relatif harus < 1e-5.
    """
    rng = np.random.default_rng(seed)
    X_small = rng.normal(size=(5, 3))
    y_small = np.array([[0.0], [1.0], [0.0], [1.0], [0.0]])
    w_pos, w_neg = 4.0, 1.0

    net = MLPFromScratch([3, 4, 1], lr=LEARNING_RATE, beta=MOMENTUM_BETA, seed=seed)
    acts = net.forward(X_small)
    gW, gb = net.backward(acts, y_small, w_pos=w_pos, w_neg=w_neg)

    analytic_grads = []
    numeric_grads = []

    for l in range(len(net.W)):
        for param, grad in [(net.W[l], gW[l]), (net.b[l], gb[l])]:
            for idx in np.ndindex(param.shape):
                orig = param[idx]

                param[idx] = orig + eps
                loss_plus = net.compute_loss(y_small, net.forward(X_small)[-1], w_pos, w_neg)

                param[idx] = orig - eps
                loss_minus = net.compute_loss(y_small, net.forward(X_small)[-1], w_pos, w_neg)

                param[idx] = orig

                numeric_grads.append((loss_plus - loss_minus) / (2.0 * eps))
                analytic_grads.append(grad[idx])

    a = np.array(analytic_grads)
    n = np.array(numeric_grads)
    rel_error = float(np.linalg.norm(a - n) / (np.linalg.norm(a) + np.linalg.norm(n) + 1e-12))
    return rel_error


def load_and_preprocess(csv_path: str):
    """
    Memuat dataset transaksi_fraud.csv, melakukan praproses:
    1. Membuang transaction_id
    2. Transformasi log(1 + x) pada amount_idr
    3. One-hot encoding pada merchant_category dan channel
    4. Stratified split 70% latih, 15% validasi, 15% uji (seed 42)
    5. Standardisasi (fit hanya pada data latih)
    """
    df_raw = pd.read_csv(csv_path)
    X_df = df_raw.drop(columns=["transaction_id", "is_fraud"]).copy()
    X_df["amount_idr"] = np.log1p(X_df["amount_idr"])
    X_df = pd.get_dummies(X_df, columns=["merchant_category", "channel"], drop_first=False, dtype=float)

    y = df_raw["is_fraud"].values.astype(float)
    indices = np.arange(len(df_raw))

    X_train, X_temp, y_train, y_temp, idx_train, idx_temp = train_test_split(
        X_df.values, y, indices, test_size=0.30, stratify=y, random_state=RANDOM_SEED
    )
    X_val, X_test, y_val, y_test, idx_val, idx_test = train_test_split(
        X_temp, y_temp, idx_temp, test_size=0.50, stratify=y_temp, random_state=RANDOM_SEED
    )

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_val_s = scaler.transform(X_val)
    X_test_s = scaler.transform(X_test)

    return {
        "df_raw": df_raw,
        "feature_names": list(X_df.columns),
        "X_train": X_train_s,
        "y_train": y_train,
        "X_val": X_val_s,
        "y_val": y_val,
        "X_test": X_test_s,
        "y_test": y_test,
        "idx_test": idx_test,
    }


def train_and_evaluate(data, beta: float, w_pos: float, w_neg: float):
    """
    Melatih model dengan mini-batch SGD + momentum, early stopping pada val loss,
    pemilihan threshold optimal pada data validasi (maksimasi F1), dan evaluasi
    satu kali pada data uji.
    """
    X_tr, y_tr = data["X_train"], data["y_train"]
    X_va, y_va = data["X_val"], data["y_val"]
    X_te, y_te = data["X_test"], data["y_test"]

    layer_dims = [X_tr.shape[1]] + HIDDEN_DIMS + [1]
    model = MLPFromScratch(layer_dims, lr=LEARNING_RATE, beta=beta, seed=RANDOM_SEED)
    rng = np.random.default_rng(RANDOM_SEED)

    y_tr_col = y_tr.reshape(-1, 1)
    y_va_col = y_va.reshape(-1, 1)

    train_losses = []
    val_losses = []
    best_val_loss = float("inf")
    best_epoch = 0
    best_weights = model.copy_weights()
    patience_counter = 0

    for epoch in range(1, MAX_EPOCHS + 1):
        perm = rng.permutation(len(X_tr))
        for start in range(0, len(X_tr), BATCH_SIZE):
            batch_idx = perm[start:start + BATCH_SIZE]
            acts = model.forward(X_tr[batch_idx])
            gW, gb = model.backward(acts, y_tr_col[batch_idx], w_pos=w_pos, w_neg=w_neg)
            model.step(gW, gb)

        tr_loss = model.compute_loss(y_tr_col, model.forward(X_tr)[-1], w_pos=w_pos, w_neg=w_neg)
        va_loss = model.compute_loss(y_va_col, model.forward(X_va)[-1], w_pos=w_pos, w_neg=w_neg)
        train_losses.append(tr_loss)
        val_losses.append(va_loss)

        if va_loss < best_val_loss - 1e-6:
            best_val_loss = va_loss
            best_epoch = epoch
            best_weights = model.copy_weights()
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= EARLY_STOP_PATIENCE:
                break

    # Kembalikan bobot terbaik berdasarkan validation loss
    model.load_weights(best_weights)

    # Pilih ambang keputusan optimal pada data validasi (maksimasi F1)
    val_probs = model.predict_proba(X_va)
    best_threshold = 0.5
    best_val_f1 = -1.0
    for thr in np.linspace(0.05, 0.95, 181):
        val_preds = (val_probs >= thr).astype(int)
        f1 = f1_score(y_va, val_preds, zero_division=0)
        if f1 > best_val_f1:
            best_val_f1 = float(f1)
            best_threshold = float(thr)

    # Evaluasi satu kali pada data uji
    test_probs = model.predict_proba(X_te)
    test_preds = (test_probs >= best_threshold).astype(int)
    cm = confusion_matrix(y_te, test_preds)

    metrics = {
        "beta": beta,
        "epochs_run": len(train_losses),
        "best_epoch": best_epoch,
        "best_val_loss": round(best_val_loss, 4),
        "val_threshold": round(best_threshold, 4),
        "val_f1": round(best_val_f1, 4),
        "test_confusion_matrix": {
            "TN": int(cm[0, 0]),
            "FP": int(cm[0, 1]),
            "FN": int(cm[1, 0]),
            "TP": int(cm[1, 1]),
        },
        "test_precision": round(float(precision_score(y_te, test_preds, zero_division=0)), 4),
        "test_recall": round(float(recall_score(y_te, test_preds, zero_division=0)), 4),
        "test_f1": round(float(f1_score(y_te, test_preds, zero_division=0)), 4),
        "test_pr_auc": round(float(average_precision_score(y_te, test_probs)), 4),
    }

    return metrics, train_losses, val_losses, test_probs, test_preds


def save_plots(res_mom, res_nom, y_test, out_dir: str):
    """Menyimpan grafik kurva loss perbandingan dan kurva Precision-Recall."""
    # 1. Grafik Loss Latih & Validasi (Momentum vs Tanpa Momentum)
    fig, ax = plt.subplots(figsize=(8.5, 5))
    ep_mom = np.arange(1, len(res_mom["train_losses"]) + 1)
    ep_nom = np.arange(1, len(res_nom["train_losses"]) + 1)

    ax.plot(ep_mom, res_mom["train_losses"], label="Train Loss (beta=0.7)", color="#1f77b4", lw=2)
    ax.plot(ep_mom, res_mom["val_losses"], "--", label="Val Loss (beta=0.7)", color="#1f77b4", lw=2)
    ax.plot(ep_nom, res_nom["train_losses"], label="Train Loss (beta=0.0)", color="#ff7f0e", lw=2)
    ax.plot(ep_nom, res_nom["val_losses"], "--", label="Val Loss (beta=0.0)", color="#ff7f0e", lw=2)

    ax.axvline(res_mom["metrics"]["best_epoch"], color="#1f77b4", ls=":", alpha=0.7,
               label=f"Best Epoch beta=0.7 (ep. {res_mom['metrics']['best_epoch']})")
    ax.axvline(res_nom["metrics"]["best_epoch"], color="#ff7f0e", ls=":", alpha=0.7,
               label=f"Best Epoch beta=0.0 (ep. {res_nom['metrics']['best_epoch']})")

    ax.set_xlabel("Epoch")
    ax.set_ylabel("Weighted Binary Cross-Entropy Loss")
    ax.set_title("Kurva Loss Latih & Validasi: Momentum (0.7) vs Tanpa Momentum (0.0)")
    ax.legend(fontsize=8.5)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "loss_perbandingan.png"), dpi=150)
    plt.close()

    # 2. Grafik Precision-Recall Curve di Data Uji
    fig, ax = plt.subplots(figsize=(7.5, 5))
    p_m, r_m, _ = precision_recall_curve(y_test, res_mom["test_probs"])
    p_n, r_n, _ = precision_recall_curve(y_test, res_nom["test_probs"])

    ax.plot(r_m, p_m, lw=2, color="#1f77b4",
            label=f"Momentum beta=0.7 (PR-AUC = {res_mom['metrics']['test_pr_auc']:.4f})")
    ax.plot(r_n, p_n, "--", lw=2, color="#ff7f0e",
            label=f"Tanpa Momentum beta=0.0 (PR-AUC = {res_nom['metrics']['test_pr_auc']:.4f})")
    ax.axhline(np.mean(y_test), color="gray", ls=":", label=f"Baseline Fraud Rate ({np.mean(y_test):.4f})")

    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Kurva Precision-Recall (Data Uji)")
    ax.legend()
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "pr_curve.png"), dpi=150)
    plt.close()


def main():
    parser = argparse.ArgumentParser(description="MLP Fraud Detection from Scratch (P10B)")
    parser.add_argument("--data", type=str, default="transaksi_fraud.csv", help="Path ke transaksi_fraud.csv")
    parser.add_argument("--out", type=str, default="hasil", help="Folder output grafik & metrik")
    args = parser.parse_args()

    os.makedirs(args.out, exist_ok=True)

    # 1. Uji kebenaran gradient checking
    rel_err = run_gradient_check(seed=RANDOM_SEED)
    print(f"[1/4] Gradient checking numerik: rel_error = {rel_err:.3e} -> {'PASS (< 1e-5)' if rel_err < 1e-5 else 'FAIL'}")
    assert rel_err < 1e-5, f"Gradient checking gagal! rel_error={rel_err}"

    # 2. Load & praproses data
    data = load_and_preprocess(args.data)
    y_train = data["y_train"]
    w_pos = float(len(y_train) / (2.0 * np.sum(y_train == 1)))
    w_neg = float(len(y_train) / (2.0 * np.sum(y_train == 0)))
    print(
        f"[2/4] Dataset siap: train={len(y_train)}, val={len(data['y_val'])}, "
        f"test={len(data['y_test'])}, fitur={data['X_train'].shape[1]} | "
        f"class_weight: w_pos={w_pos:.4f}, w_neg={w_neg:.4f}"
    )

    # 3. Latih model utama (beta=0.7) dan pembanding (beta=0.0)
    m_mom, tr_mom, va_mom, tp_mom, pred_mom = train_and_evaluate(data, beta=MOMENTUM_BETA, w_pos=w_pos, w_neg=w_neg)
    m_nom, tr_nom, va_nom, tp_nom, pred_nom = train_and_evaluate(data, beta=0.0, w_pos=w_pos, w_neg=w_neg)
    print(f"[3/4] Selesai latih -> Momentum (beta={MOMENTUM_BETA}): F1={m_mom['test_f1']}, PR-AUC={m_mom['test_pr_auc']} (best ep. {m_mom['best_epoch']})")
    print(f"      Pembanding    -> Tanpa Mom (beta=0.0): F1={m_nom['test_f1']}, PR-AUC={m_nom['test_pr_auc']} (best ep. {m_nom['best_epoch']})")

    # 4. Simpan grafik, metrik.json, dan contoh False Negative
    save_plots(
        {"metrics": m_mom, "train_losses": tr_mom, "val_losses": va_mom, "test_probs": tp_mom},
        {"metrics": m_nom, "train_losses": tr_nom, "val_losses": va_nom, "test_probs": tp_nom},
        data["y_test"],
        args.out,
    )

    fn_mask = (data["y_test"] == 1) & (pred_mom == 0)
    fn_df = data["df_raw"].iloc[data["idx_test"][fn_mask]].copy()
    fn_df["pred_prob"] = np.round(tp_mom[fn_mask], 4)
    fn_examples = fn_df[[
        "transaction_id", "amount_idr", "hour", "merchant_category", "channel",
        "distance_from_home_km", "is_foreign", "txn_count_24h",
        "amount_to_avg_ratio", "new_device", "failed_pin_24h", "pred_prob"
    ]].head(5).to_dict(orient="records")

    output_json = {
        "mahasiswa": {"nim": NIM, "nama": NAMA},
        "konfigurasi": {
            "hidden_layers": HIDDEN_DIMS,
            "hidden_activation": HIDDEN_ACTIVATION,
            "output_activation": OUTPUT_ACTIVATION,
            "learning_rate": LEARNING_RATE,
            "momentum_beta": MOMENTUM_BETA,
            "batch_size": BATCH_SIZE,
            "max_epochs": MAX_EPOCHS,
            "early_stopping_patience": EARLY_STOP_PATIENCE,
            "seed": RANDOM_SEED,
            "imbalance_handling": {
                "method": "balanced_class_weight",
                "w_pos": round(w_pos, 4),
                "w_neg": round(w_neg, 4),
            },
        },
        "gradient_check": {
            "relative_error": rel_err,
            "passed": bool(rel_err < 1e-5),
        },
        "hasil_dengan_momentum": m_mom,
        "hasil_tanpa_momentum": m_nom,
        "contoh_false_negative": fn_examples,
    }

    metrik_path = os.path.join(args.out, "metrik.json")
    with open(metrik_path, "w", encoding="utf-8") as f:
        json.dump(output_json, f, indent=2)

    print(f"[4/4] Output tersimpan di folder '{args.out}/' (metrik.json, loss_perbandingan.png, pr_curve.png)")


if __name__ == "__main__":
    main()
