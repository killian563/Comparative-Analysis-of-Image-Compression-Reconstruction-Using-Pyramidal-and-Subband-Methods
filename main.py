import os
import itertools
import numpy as np
import pywt
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from skimage import data
from skimage.util import img_as_float
from skimage.metrics import peak_signal_noise_ratio as sk_psnr
from skimage.metrics import structural_similarity as sk_ssim

OUT_DIR = os.environ.get("OUT_DIR", ".")

def entropy_bits_per_symbol(arr):
    _, counts = np.unique(arr, return_counts=True)
    p = counts / counts.sum()
    return -np.sum(p * np.log2(p))


def estimate_bpp(bands, n_pixels):
    bits = 0.0
    for a in bands:
        flat = a.astype(np.int32).ravel()
        if flat.size:
            bits += entropy_bits_per_symbol(flat) * flat.size
    return bits / n_pixels


def q_uniform(c, s):
    return np.round(c / s).astype(np.int32)


def dq_uniform(q, s):
    return q.astype(np.float64) * s


def q_deadzone(c, s, theta=0.33):
    return (np.sign(c) * np.floor(np.abs(c) / s + theta)).astype(np.int32)


def dq_deadzone(q, s):
    return q.astype(np.float64) * s

def gauss_pyr(img, levels):
    gp = [img.astype(np.float64)]
    for _ in range(levels):
        gp.append(cv2.pyrDown(gp[-1]))
    return gp


def up(img, like):
    return cv2.pyrUp(img, dstsize=(like.shape[1], like.shape[0]))


def codec_P1(img, levels, step):
    gp = gauss_pyr(img, levels)
    lp = [gp[i] - up(gp[i + 1], gp[i]) for i in range(levels)] + [gp[-1]]
    steps = [step] * levels + [max(step / 4.0, 1.0)]
    q = [q_uniform(b, s) for b, s in zip(lp, steps)]
    dq = [dq_uniform(x, s) for x, s in zip(q, steps)]
    rec = dq[-1]
    for i in range(levels - 1, -1, -1):
        rec = up(rec, dq[i]) + dq[i]
    return np.clip(rec, 0, 255), estimate_bpp(q, img.size)


def codec_P2(img, levels, step):
    gp = gauss_pyr(img, levels)
    s_top = max(step / 4.0, 1.0)
    q_top = q_uniform(gp[-1], s_top)
    rec = dq_uniform(q_top, s_top)
    qs = [q_top]
    for i in range(levels - 1, -1, -1):
        pred = up(rec, gp[i])
        resid = gp[i] - pred            # G_i мінус розширений ВІДНОВЛЕНИЙ G_{i+1}
        q = q_uniform(resid, step)
        rec = pred + dq_uniform(q, step)
        qs.append(q)
    return np.clip(rec, 0, 255), estimate_bpp(qs, img.size)


# ---------------------------------------------------------------- субсмуги
def _subband_codec(img, levels, step, wavelet, level_decay=0.8, theta=0.33):
    co = pywt.wavedec2(img.astype(np.float64), wavelet, level=levels)
    s_a = max(step / 4.0, 1.0)
    qA = q_deadzone(co[0], s_a, theta=0.5)
    bands, qco, steps = [qA], [qA], []
    for k, det in enumerate(co[1:], start=1):
        s = max(step * (level_decay ** (levels - k)), 1.0)
        steps.append(s)
        qd = tuple(q_deadzone(d, s, theta) for d in det)
        qco.append(qd)
        bands.extend(qd)
    dco = [dq_deadzone(qA, s_a)]
    for s, qd in zip(steps, qco[1:]):
        dco.append(tuple(dq_deadzone(d, s) for d in qd))
    rec = pywt.waverec2(dco, wavelet)[:img.shape[0], :img.shape[1]]
    return np.clip(rec, 0, 255), estimate_bpp(bands, img.size)


def codec_S1(img, levels, step):
    return _subband_codec(img, levels, step, "bior4.4")


def codec_S2(img, levels, step):
    return _subband_codec(img, levels, step, "db4")


METHODS = {
    "P1: Піраміда Лапласа": (codec_P1, "tab:orange", "o"),
    "P2: Піраміда Гаусса": (codec_P2, "tab:red", "^"),
    "S1: ДВП bior4.4 (CDF 9/7)": (codec_S1, "tab:blue", "s"),
    "S2: Вейвлети Добеші db4": (codec_S2, "tab:green", "D"),
}


# ---------------------------------------------------------------- метрики
def metrics(orig, rec):
    """Повертає (MSE, PSNR, SSIM)."""
    mse = float(np.mean((orig.astype(np.float64) - rec.astype(np.float64)) ** 2))
    psnr = sk_psnr(orig, rec, data_range=255)
    ssim = sk_ssim(orig, rec, data_range=255)
    return mse, psnr, ssim


def sorted_curve(bpp, val):
    o = np.argsort(bpp)
    return np.array(bpp)[o], np.array(val)[o]


def mean_psnr_gain(A, B, n=100):
    (bA, pA), (bB, pB) = A, B
    lo, hi = max(bA.min(), bB.min()), min(bA.max(), bB.max())
    if hi <= lo:
        return np.nan
    g = np.linspace(lo, hi, n)
    return float(np.mean(np.interp(g, bA, pA) - np.interp(g, bB, pB)))


def mean_mse_ratio(A, B, n=100):
    (bA, mA), (bB, mB) = A, B
    lo, hi = max(bA.min(), bB.min()), min(bA.max(), bB.max())
    if hi <= lo:
        return np.nan
    g = np.linspace(lo, hi, n)
    lr = np.log(np.interp(g, bA, mA)) - np.log(np.interp(g, bB, mB))
    return float(np.exp(np.mean(lr)))


def bpp_at_psnr(curve, target):
    b, p = curve
    o = np.argsort(p)
    return float(np.interp(target, p[o], b[o]))


def main():
    img = img_as_float(data.camera()).astype(np.float64) * 255.0
    levels = 4
    steps = [2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64]

    # res[метод] = список (крок, bpp, MSE, PSNR, SSIM, rec)
    res = {m: [] for m in METHODS}
    for step in steps:
        for name, (fn, _, _) in METHODS.items():
            rec, bpp = fn(img, levels, step)
            mse, psnr, ssim = metrics(img, rec)
            res[name].append((step, bpp, mse, psnr, ssim, rec))

    for name in METHODS:
        print(f"\n{name}")
        print(f"{'крок':>5} {'bpp':>8} {'MSE':>10} {'PSNR,дБ':>9} {'SSIM':>7}")
        for step, bpp, mse, psnr, ssim, _ in res[name]:
            print(f"{step:>5} {bpp:>8.3f} {mse:>10.2f} {psnr:>9.2f} {ssim:>7.4f}")

    names = list(METHODS)
    short = [n.split(":")[0] for n in names]
    c_psnr = {m: sorted_curve([r[1] for r in res[m]], [r[3] for r in res[m]]) for m in METHODS}
    c_mse = {m: sorted_curve([r[1] for r in res[m]], [r[2] for r in res[m]]) for m in METHODS}

    # --- парне порівняння "кожен з кожним"
    n = len(names)
    M = np.zeros((n, n))      # виграш PSNR, дБ
    R = np.ones((n, n))       # відношення MSE_рядка / MSE_стовпця
    for i, j in itertools.product(range(n), range(n)):
        if i != j:
            M[i, j] = mean_psnr_gain(c_psnr[names[i]], c_psnr[names[j]])
            R[i, j] = mean_mse_ratio(c_mse[names[i]], c_mse[names[j]])

    print("\nВиграш PSNR (дБ) методу-РЯДКА над методом-СТОВПЦЕМ при однаковому bpp")
    print("      " + " ".join(f"{s:>7}" for s in short))
    for i in range(n):
        print(f"{short[i]:>5} " + " ".join(f"{M[i, j]:>7.2f}" for j in range(n)))

    print("\nВідношення MSE (рядок / стовпець) при однаковому bpp; <1 - рядок кращий")
    print("      " + " ".join(f"{s:>7}" for s in short))
    for i in range(n):
        print(f"{short[i]:>5} " + " ".join(f"{R[i, j]:>7.3f}" for j in range(n)))

    print("\nШвидкість (bpp), потрібна для заданого PSNR:")
    targets = [28, 32, 36, 40]
    print(f"{'метод':<30}" + "".join(f"{t:>9} дБ" for t in targets))
    for nm in names:
        b, p = c_psnr[nm]
        vals = [f"{bpp_at_psnr(c_psnr[nm], t):>12.3f}" if p.min() <= t <= p.max() else f"{'-':>12}"
                for t in targets]
        print(f"{nm:<30}" + "".join(vals))

    # --- криві швидкість-спотворення: MSE, PSNR, SSIM
    fig, ax = plt.subplots(1, 3, figsize=(20, 5.5))
    for nm, (_, c, mk) in METHODS.items():
        bpp = [r[1] for r in res[nm]]
        ax[0].plot(bpp, [r[2] for r in res[nm]], marker=mk, color=c, label=nm)
        ax[1].plot(bpp, [r[3] for r in res[nm]], marker=mk, color=c, label=nm)
        ax[2].plot(bpp, [r[4] for r in res[nm]], marker=mk, color=c, label=nm)
    ax[0].set_yscale("log"); ax[0].set_ylabel("MSE (лог. шкала)")
    ax[0].set_title("Швидкість–спотворення: MSE")
    ax[1].set_ylabel("PSNR, дБ"); ax[1].set_title("Швидкість–спотворення: PSNR")
    ax[2].set_ylabel("SSIM"); ax[2].set_title("Швидкість–спотворення: SSIM")
    for a in ax:
        a.set_xlabel("Швидкість, біт/піксель"); a.grid(alpha=.3, which="both"); a.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "rd_all_methods.png"), dpi=150)
    plt.close()

    # --- теплові карти парного порівняння (PSNR та MSE)
    fig, ax = plt.subplots(1, 2, figsize=(13, 5.5))
    vmax = np.nanmax(np.abs(M))
    im = ax[0].imshow(M, cmap="RdYlGn", vmin=-vmax, vmax=vmax)
    for i in range(n):
        for j in range(n):
            ax[0].text(j, i, f"{M[i, j]:+.2f}", ha="center", va="center", fontsize=11)
    ax[0].set_title("Виграш PSNR, дБ: рядок над стовпцем\n(при однаковому bpp)")
    plt.colorbar(im, ax=ax[0], fraction=0.046)

    lr = np.log2(R)
    vm = np.nanmax(np.abs(lr))
    im = ax[1].imshow(-lr, cmap="RdYlGn", vmin=-vm, vmax=vm)   # зелений = MSE рядка менша
    for i in range(n):
        for j in range(n):
            ax[1].text(j, i, f"{R[i, j]:.2f}", ha="center", va="center", fontsize=11)
    ax[1].set_title("Відношення MSE: рядок / стовпець\n(<1 і зелений - рядок кращий)")
    plt.colorbar(im, ax=ax[1], fraction=0.046)
    for a in ax:
        a.set_xticks(range(n)); a.set_xticklabels(short)
        a.set_yticks(range(n)); a.set_yticklabels(short)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "pairwise_matrix.png"), dpi=150)
    plt.close()

    # --- візуальне порівняння при ~1 bpp
    target_bpp = 1.0
    chosen = {}
    for nm, (fn, _, _) in METHODS.items():
        best = min(np.arange(2, 90, 0.5), key=lambda s: abs(fn(img, levels, s)[1] - target_bpp))
        rec, bpp = fn(img, levels, best)
        chosen[nm] = (rec, bpp, *metrics(img, rec))

    fig, ax = plt.subplots(2, 5, figsize=(22, 9.5))
    ax[0, 0].imshow(img, cmap="gray", vmin=0, vmax=255)
    ax[0, 0].set_title("Оригінал")
    for k, nm in enumerate(names, start=1):
        rec, bpp, mse, psnr, ssim = chosen[nm]
        ax[0, k].imshow(rec, cmap="gray", vmin=0, vmax=255)
        ax[0, k].set_title(f"{nm}\nbpp={bpp:.2f}, MSE={mse:.1f}, PSNR={psnr:.2f}, SSIM={ssim:.3f}",
                           fontsize=10)
        ax[1, k].imshow(np.abs(img - rec), cmap="inferno", vmin=0, vmax=30)
        ax[1, k].set_title("|похибка|", fontsize=10)
    for a in ax.ravel():
        a.axis("off")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "visual_all_methods_1bpp.png"), dpi=110)
    plt.close()

    print("\nПорівняння при ~1.0 біт/піксель:")
    for nm in names:
        _, bpp, mse, psnr, ssim = chosen[nm]
        print(f"{nm:<30} bpp={bpp:.3f}  MSE={mse:8.2f}  PSNR={psnr:.2f} дБ  SSIM={ssim:.4f}")


if __name__ == "__main__":
    main()