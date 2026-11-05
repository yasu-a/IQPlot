"""Step 3: 連続駆動による共振器内部の複素振幅、反射波、復調IQを描く。"""

import numpy as np
from matplotlib.figure import Figure
from qutip import basis, mesolve, qeye, sigmaz, tensor
from scipy.signal import butter, sosfiltfilt

from .common import a_r, create_output_path, kappa, n_fock, omega, omega_r, psi_r0
from .step1 import drive_coefficient


def main() -> None:
    """量子ビットの2状態について、3種類の反射読み出し関連の図を作る。"""
    # --- Step 3 固有のパラメータ（既存のStep 3と同じ） ---
    f_q = 5.0                       # 量子ビット周波数 [GHz]
    omega_q = 2 * np.pi * f_q      # 量子ビット角周波数 [rad/ns]
    f_chi = 0.02                   # χ/(2π) [GHz]
    chi = 2 * np.pi * f_chi        # 分散シフト [rad/ns]
    omega_d = omega_r              # 駆動角周波数 [rad/ns]
    times = np.linspace(0, 40, 2001)  # 時間 [ns]、約50点/周期

    # --- 複合系の演算子：qubit ⊗ resonator ---
    i_q = qeye(2)
    i_r = qeye(n_fock)
    sz = tensor(sigmaz(), i_r)
    a = tensor(i_q, a_r)
    n = a.dag() * a

    # --- ハミルトニアン：駆動は計算終了までON ---
    h0 = omega_q / 2 * sz + omega_r * n + chi * sz * n
    h_t = [h0, [omega * (a + a.dag()), drive_coefficient]]
    c_ops = [np.sqrt(kappa) * a]

    initial_states = {
        0: tensor(basis(2, 0), psi_r0),
        1: tensor(basis(2, 1), psi_r0),
    }

    # --- 共振器内部の複素振幅を計算 ---
    alphas_rot = {}
    for qubit_state, psi_init in initial_states.items():
        result = mesolve(
            h_t,
            psi_init,
            times,
            c_ops=c_ops,
            e_ops=[a],
            args={"omega_d": omega_d},
            options={
                "rtol": 1e-9,
                "atol": 1e-11,
                "nsteps": 10000,
                "max_step": 0.02,
            },
        )
        alpha_lab = np.asarray(result.expect[0], dtype=complex)
        alphas_rot[qubit_state] = alpha_lab * np.exp(1j * omega_d * times)

    # --- 図1：共振器内部の複素振幅 ---
    fig = Figure(figsize=(7, 7))
    ax = fig.subplots()
    for qubit_state, alpha in alphas_rot.items():
        line, = ax.plot(
            alpha.real, alpha.imag,
            linewidth=1.6,
            label=fr"Qubit $|{qubit_state}\rangle$",
        )
        ax.scatter(
            [alpha[-1].real], [alpha[-1].imag],
            color=line.get_color(), s=48, zorder=3,
        )
    ax.scatter([0], [0], marker="x", color="black", s=60, label="Initial vacuum")
    ax.set_xlabel(r"$\operatorname{Re}[\tilde{\alpha}(t)]$")
    ax.set_ylabel(r"$\operatorname{Im}[\tilde{\alpha}(t)]$")
    ax.set_title("Continuous-drive resonator field trajectories")
    ax.set_aspect("equal", adjustable="box")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(create_output_path("step3_alpha_plane.png"), dpi=180)

    # --- 片側反射ポートの入出力関係 ---
    # κ_ext = κ、内部損失なし。入射波は駆動項と整合するRWAで設定。
    kappa_ext = kappa
    alpha_in_rot = -1j * omega / (2 * np.sqrt(kappa_ext))
    reflected_rot = {
        qubit_state: alpha_in_rot - np.sqrt(kappa_ext) * alpha
        for qubit_state, alpha in alphas_rot.items()
    }

    # --- 図2：実数の反射波形（振動そのものを表示） ---
    # b_out,lab(t) = b_out,rot(t) exp(-i ω_d t)
    # 正規化した実数波形を 2 Re[b_out,lab(t)] で定義する。
    carrier = np.exp(-1j * omega_d * times)
    reflected_waves = {
        qubit_state: 2 * np.real(reflected * carrier)
        for qubit_state, reflected in reflected_rot.items()
    }

    fig = Figure(figsize=(10, 7))
    ax_all, ax_zoom = fig.subplots(2, 1)
    for qubit_state, wave in reflected_waves.items():
        line, = ax_all.plot(
            times, wave, linewidth=1.0,
            label=fr"Qubit $|{qubit_state}\rangle$",
        )
        ax_zoom.plot(times, wave, linewidth=1.5, color=line.get_color())
    ax_all.set_title("Reflected microwave: real-valued field waveform")
    ax_all.set_ylabel("Reflected field [arb. units]")
    ax_all.grid(alpha=0.3)
    ax_all.legend()
    ax_zoom.set_xlim(times[-1] - 4.0, times[-1])
    ax_zoom.set_xlabel("Time [ns]")
    ax_zoom.set_ylabel("Reflected field [arb. units]")
    ax_zoom.set_title("Last 4 ns (zoom)")
    ax_zoom.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(create_output_path("step3_reflected_wave.png"), dpi=180)

    # --- 直交復調：実数の反射波からI(t), Q(t)を求める ---
    # wave(t) = 2 [ I(t) cos(ω_d t) + Q(t) sin(ω_d t) ]
    # したがって wave*cos と wave*sin の低周波成分を取り出せばよい。
    dt_ns = times[1] - times[0]
    sample_rate = 1.0 / dt_ns     # [GHz]（1/ns）
    cutoff = 0.20                 # 復調後のLPF遮断周波数 [GHz]
    sos = butter(4, cutoff, btype="low", fs=sample_rate, output="sos")

    iq_signals = {}
    # フィルタ端の人工的な過渡変化を避けるため、両端の包絡線を延長する。
    guard_points = int(np.ceil(8.0 / dt_ns))
    times_before = times[0] - dt_ns * np.arange(guard_points, 0, -1)
    times_after = times[-1] + dt_ns * np.arange(1, guard_points + 1)
    extended_times = np.concatenate([times_before, times, times_after])

    for qubit_state, wave in reflected_waves.items():
        reflected = reflected_rot[qubit_state]
        before = 2 * np.real(reflected[0] * np.exp(-1j * omega_d * times_before))
        after = 2 * np.real(reflected[-1] * np.exp(-1j * omega_d * times_after))
        extended_wave = np.concatenate([before, wave, after])

        # 同期検波と低域通過フィルタ（オフラインのゼロ位相処理）。
        i_all = sosfiltfilt(
            sos, extended_wave * np.cos(omega_d * extended_times)
        )
        q_all = sosfiltfilt(
            sos, extended_wave * np.sin(omega_d * extended_times)
        )
        core = slice(guard_points, guard_points + len(times))
        iq_signals[qubit_state] = i_all[core] + 1j * q_all[core]

    # --- 図3：復調後の反射波IQ軌道 ---
    fig = Figure(figsize=(7, 7))
    ax = fig.subplots()
    for qubit_state, iq in iq_signals.items():
        line, = ax.plot(
            iq.real, iq.imag, linewidth=1.6,
            label=fr"Qubit $|{qubit_state}\rangle$",
        )
        ax.scatter(
            [iq[-1].real], [iq[-1].imag],
            color=line.get_color(), s=48, zorder=3,
        )
        print(
            f"Qubit |{qubit_state}>: "
            f"I(40 ns) = {iq[-1].real:+.6f}, "
            f"Q(40 ns) = {iq[-1].imag:+.6f}"
        )

    ax.set_xlabel(r"Demodulated $I(t)$ [arb. units]")
    ax.set_ylabel(r"Demodulated $Q(t)$ [arb. units]")
    ax.set_title("Reflected microwave: demodulated IQ trajectories")
    ax.set_aspect("equal", adjustable="box")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(create_output_path("step3_reflected_iq.png"), dpi=180)


if __name__ == "__main__":
    main()
