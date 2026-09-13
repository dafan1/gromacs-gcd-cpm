#!/usr/bin/env python3
"""
Memristor comprehensive analysis using the exact charge extraction logic from
Extract_Electrode_Charges_All_2.py. Reads out_charge.txt (raw atomic charges)
and itpgcd.bin (electrode grouping), computes net charge per electrode group,
then performs I=dQ/dt, G, IV, QV, GV, switching ratio (per cycle), switching charge/energy.
All plots use only complete cycles. IV/QV/GV loops are colored by cycle index.
Time unit: ps (picoseconds).
"""

import sys
import os
import struct
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import savgol_filter
from scipy.interpolate import interp1d
from scipy.integrate import trapezoid
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression
import argparse
import warnings
from matplotlib.collections import LineCollection

# ============================================================================
# The following functions are copied directly from Extract_Electrode_Charges_All_2.py without any modification
# ============================================================================

def read_itpgcd(filename):
    """Read the itpgcd.bin binary file, return lists of voltages and ids"""
    with open(filename, 'rb') as f:
        data = f.read()
    offset = 0
    offset += 4*4
    offset += 2*8
    offset += 5*4
    offset += 4
    offset += 8
    offset += 4
    offset += 4
    offset += 8
    offset += 8
    offset += 8
    offset += 8
    NUserSelectGrid = struct.unpack_from('i', data, offset)[0]
    offset += 4
    voltages = []
    ids = []
    for i in range(NUserSelectGrid):
        offset += 3*8
        v = struct.unpack_from('d', data, offset)[0]
        offset += 8
        idx = struct.unpack_from('i', data, offset)[0]
        offset += 4
        voltages.append(v)
        ids.append(idx)
    return voltages, ids

def group_by_voltage(voltages, tol=1e-6):
    """Group by voltage value, return {voltage: [indices]}"""
    groups = {}
    for i, v in enumerate(voltages):
        assigned = False
        for key in list(groups.keys()):
            if abs(v - key) < tol:
                groups[key].append(i)
                assigned = True
                break
        if not assigned:
            groups[v] = [i]
    return groups

def read_charge_file(filepath, start_frame=0):
    """
    Read the raw atomic charge file (out_charge.txt), with all atom charges on each line.
    Read line by line, try to convert to a list of floats, and skip the line if conversion fails (tolerating text headers).
    Return a numpy array of shape (nframes, natoms).
    """
    charges = []
    with open(filepath, 'r') as f:
        for i, line in enumerate(f):
            if i < start_frame:
                continue
            line = line.strip()
            if not line:
                continue
            try:
                row = np.array([float(x) for x in line.split()])
            except ValueError:
                # Non-numeric line (e.g., comment header), skip
                continue
            charges.append(row)
    if not charges:
        return np.empty((0, 0))
    return np.array(charges)

def process_charges(groups, output_prefix, charge_file=None, charge_matrix=None,
                    start_frame=0, start_time=0.0, dt=1.0):
    """
    Copied completely from the reference script; computes the net charge of each electrode group.
    Returns (Q_array, times, group_labels, sorted_voltages)
    """
    if charge_matrix is None:
        if charge_file is None:
            raise ValueError("Either charge_file or charge_matrix must be given.")
        charge_matrix = read_charge_file(charge_file, start_frame)
    nframes, natoms = charge_matrix.shape
    if nframes == 0:
        raise RuntimeError("No frames loaded.")

    sorted_groups = sorted(groups.items(), key=lambda x: x[0])
    group_labels = [f"{v:.3f} V" for v, _ in sorted_groups]
    indices_lists = [indices for _, indices in sorted_groups]

    Q_accum = []
    for frame_idx in range(nframes):
        charges = charge_matrix[frame_idx, :]
        Q_frame = [np.sum(charges[indices]) for indices in indices_lists]
        Q_accum.append(Q_frame)
        if (frame_idx+1) % 1000 == 0:
            print(f"Processed {frame_idx+1} frames...")

    Q_array = np.array(Q_accum)
    times = np.arange(nframes) * dt + start_time

    sorted_voltages = [v for v, _ in sorted_groups]
    return Q_array, times, group_labels, sorted_voltages

# ============================================================================
# The following are new features for memristor analysis
# ============================================================================

def load_voltage_from_bulk(filename):
    """Read differential voltage V = V_pos - V_neg from BulkOUT.dat"""
    data = np.loadtxt(filename)
    if data.shape[1] < 5:
        raise ValueError("BulkOUT.dat must have at least 5 columns: x y z V_pos V_neg")
    V_pos = data[:, 3]
    V_neg = data[:, 4]
    return V_pos - V_neg

def compute_phase(t, period, start_phase):
    return (t / period + start_phase) % 1.0

def smooth_and_derivative(t, Q, window=51, order=3, no_smooth=False):
    if not no_smooth:
        if window > len(Q):
            window = len(Q) if len(Q) % 2 == 1 else len(Q)-1
        if window < 3:
            window = 3
        Q_smooth = savgol_filter(Q, window, order)
    else:
        Q_smooth = Q
    return Q_smooth, np.gradient(Q_smooth, t)

def compute_G_R(V, I):
    with np.errstate(divide='ignore', invalid='ignore'):
        G = np.where(np.abs(V) > 1e-12, I / V, np.nan)
        R = np.where(np.abs(I) > 1e-12, V / I, np.nan)
    return G, R

def fit_quarter_segments(t, Q, phase, period, fit_degree=3):
    """
    Divide cycles by cycle index and fit only complete cycles (frame count equal to period/dt).
    Returns the Q_fit array and full_cycle_mask (a boolean array marking points of complete cycles).
    """
    dt = t[1] - t[0] if len(t) > 1 else 1.0
    frames_per_cycle = int(round(period / dt))
    cycle_indices = np.floor(t / period).astype(int)
    unique_cycles = np.unique(cycle_indices)
    total_cycles = len(unique_cycles)
    fitted_cycles = 0
    Q_fit = np.full_like(Q, np.nan)
    full_cycle_mask = np.zeros_like(t, dtype=bool)

    for cyc in unique_cycles:
        mask_cyc = (cycle_indices == cyc)
        npts = np.sum(mask_cyc)
        if npts != frames_per_cycle:
            continue
        idx_cyc = np.where(mask_cyc)[0]
        t_cyc = t[idx_cyc]
        Q_cyc = Q[idx_cyc]
        phase_cyc = phase[idx_cyc]
        phase_cyc = np.where(phase_cyc >= 1.0, 0.0, phase_cyc)

        # Check whether all four segments have enough points
        valid = True
        seg_indices_list = []
        for seg in range(4):
            seg_low = seg * 0.25
            seg_high = (seg + 1) * 0.25
            mask_seg = (phase_cyc >= seg_low) & (phase_cyc < seg_high)
            seg_indices = np.where(mask_seg)[0]
            seg_indices_list.append(seg_indices)
            if len(seg_indices) < fit_degree + 1:
                valid = False
                break
        if not valid:
            continue

        fitted_cycles += 1
        full_cycle_mask[idx_cyc] = True
        for seg in range(4):
            seg_indices = seg_indices_list[seg]
            t_seg = t_cyc[seg_indices]
            Q_seg = Q_cyc[seg_indices]
            poly = PolynomialFeatures(degree=fit_degree)
            X = poly.fit_transform(t_seg.reshape(-1, 1))
            model = LinearRegression().fit(X, Q_seg)
            X_full = poly.transform(t_seg.reshape(-1, 1))
            Q_fit[idx_cyc[seg_indices]] = model.predict(X_full)

    print(f"Fitted {fitted_cycles} complete cycles out of {total_cycles} total cycles.")
    print(f"Number of data points belonging to complete cycles: {np.sum(full_cycle_mask)}")
    return Q_fit, full_cycle_mask

def extract_switching_ratio(t, V, I, period, start_phase, vread_num=20, vmax=None):
    if vmax is None:
        vmax = np.max(np.abs(V))
    v_read = np.linspace(0, vmax, vread_num)

    cycle_indices = np.floor(t / period).astype(int)
    unique_cycles = np.unique(cycle_indices)
    all_ratios = []

    for cyc in unique_cycles:
        mask = (cycle_indices == cyc)
        t_cyc = t[mask]
        V_cyc = V[mask]
        I_cyc = I[mask]

        mask_pos = (V_cyc >= 0) & (V_cyc <= vmax * 1.1)
        if np.sum(mask_pos) < 10:
            continue
        V_pos = V_cyc[mask_pos]
        I_pos = I_cyc[mask_pos]
        t_pos = t_cyc[mask_pos]

        sort_idx = np.argsort(t_pos)
        t_pos = t_pos[sort_idx]
        V_pos = V_pos[sort_idx]
        I_pos = I_pos[sort_idx]

        idx_max = np.argmax(V_pos)
        if idx_max < 2 or idx_max >= len(V_pos)-2:
            continue

        start_idx = None
        for i in range(idx_max):
            if V_pos[i] < vmax * 0.05:
                start_idx = i
                break
        if start_idx is None:
            start_idx = 0
        V_rise = V_pos[start_idx:idx_max+1]
        I_rise = I_pos[start_idx:idx_max+1]

        end_idx = None
        for i in range(len(V_pos)-1, idx_max, -1):
            if V_pos[i] < vmax * 0.05:
                end_idx = i
                break
        if end_idx is None:
            end_idx = len(V_pos)-1
        V_fall = V_pos[idx_max:end_idx+1]
        I_fall = I_pos[idx_max:end_idx+1]

        I_rise_interp = np.full_like(v_read, np.nan)
        I_fall_interp = np.full_like(v_read, np.nan)

        if len(V_rise) > 3:
            try:
                f_rise = interp1d(V_rise, I_rise, kind='linear', fill_value='extrapolate')
                I_rise_interp = f_rise(v_read)
            except:
                pass
        if len(V_fall) > 3:
            try:
                V_fall_sorted = V_fall[::-1]
                I_fall_sorted = I_fall[::-1]
                f_fall = interp1d(V_fall_sorted, I_fall_sorted, kind='linear', fill_value='extrapolate')
                I_fall_interp = f_fall(v_read)
            except:
                pass

        I_rise_abs = np.abs(I_rise_interp)
        I_fall_abs = np.abs(I_fall_interp)
        with np.errstate(divide='ignore', invalid='ignore'):
            ratio = np.where((I_rise_abs > 0) & (I_fall_abs > 0),
                             np.maximum(I_rise_abs, I_fall_abs) / np.minimum(I_rise_abs, I_fall_abs),
                             np.nan)
        all_ratios.append(ratio)

    if len(all_ratios) == 0:
        return v_read, np.full_like(v_read, np.nan), np.full_like(v_read, np.nan), np.array([])

    ratios_array = np.array(all_ratios)
    mean_ratio = np.nanmean(ratios_array, axis=0)
    std_ratio = np.nanstd(ratios_array, axis=0)
    return v_read, mean_ratio, std_ratio, ratios_array

def plot_switching_ratio(v_read, ratios_matrix, output_prefix):
    """
    Plot the switching ratio curve for each cycle, with a logarithmic y-axis and absolute values.
    """
    n_cycles = ratios_matrix.shape[0]
    fig, ax = plt.subplots(figsize=(10, 6))
    
    cmap = plt.cm.viridis
    colors = cmap(np.linspace(0, 1, n_cycles))
    
    ratios_matrix = np.abs(ratios_matrix)
    ratios_matrix = np.where(ratios_matrix < 1e-15, 1e-15, ratios_matrix)
    
    for i in range(n_cycles):
        ax.plot(v_read, ratios_matrix[i, :], color=colors[i], lw=1.0, alpha=0.6)
    
    ax.set_xlabel('Voltage (V)')
    ax.set_ylabel('Switching Ratio (I_max / I_min)')
    ax.set_title(f'Switching Ratio vs Read Voltage (per cycle, {n_cycles} cycles)')
    ax.grid(True, linestyle='--', alpha=0.6)
    ax.set_yscale('log')
    
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(vmin=0, vmax=n_cycles-1))
    sm.set_array([])
    cbar = plt.colorbar(sm, ax=ax, label='Cycle Index')
    
    out_data = f"{output_prefix}_switching_ratio_per_cycle.txt"
    header = "Voltage\t" + "\t".join([f"Cycle_{i}" for i in range(n_cycles)])
    np.savetxt(out_data, np.column_stack((v_read, ratios_matrix.T)),
               header=header, comments='', delimiter='\t')
    print(f"Switching ratio per cycle data saved to {out_data}")
    
    out_fig = f"{output_prefix}_switching_ratio_per_cycle.png"
    plt.savefig(out_fig, dpi=300, bbox_inches='tight')
    print(f"Switching ratio per cycle plot saved to {out_fig}")
    plt.close()

def compute_cycle_energy_charge(t, V, I, period):
    cycle_indices = np.floor(t / period).astype(int)
    unique_cycles = np.unique(cycle_indices)
    cycles = []
    Q_transfer = []
    E_cycle = []
    for cyc in unique_cycles:
        mask = (cycle_indices == cyc)
        if np.sum(mask) < 5:
            continue
        t_cyc = t[mask]
        V_cyc = V[mask]
        I_cyc = I[mask]
        if not np.all(np.diff(t_cyc) > 0):
            continue
        Q_transfer.append(trapezoid(np.abs(I_cyc), t_cyc))
        E_cycle.append(trapezoid(V_cyc * I_cyc, t_cyc))
        cycles.append(cyc)
    return np.array(cycles), np.array(Q_transfer), np.array(E_cycle)

def plot_cycle_energy_charge(cycles, Q_transfer, E_cycle, output_prefix):
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8), sharex=True)
    ax1.plot(cycles, Q_transfer, 'o-', color='blue')
    ax1.set_ylabel('Switching Charge Q (e)')
    ax1.grid(True, linestyle='--', alpha=0.6)
    ax1.set_title('Switching Charge per Cycle')

    ax2.plot(cycles, E_cycle, 's-', color='red')
    ax2.set_xlabel('Cycle Number')
    ax2.set_ylabel('Switching Energy (a.u.)')
    ax2.grid(True, linestyle='--', alpha=0.6)
    ax2.set_title('Switching Energy per Cycle')

    plt.tight_layout()
    out_fig = f"{output_prefix}_cycle_energy_charge.png"
    plt.savefig(out_fig, dpi=300, bbox_inches='tight')
    print(f"Cycle energy/charge plot saved to {out_fig}")
    plt.close()

    out_data = f"{output_prefix}_cycle_energy_charge.txt"
    np.savetxt(out_data, np.column_stack((cycles, Q_transfer, E_cycle)),
               header="Cycle\tQ_switch\tE_switch", comments='')
    print(f"Cycle energy/charge data saved to {out_data}")

def plot_results(t, Q_raw, Q_fit, V, I, G, R, phase, period, output_prefix, fit_degree):
    """
    Generate six separate PNG plots, using complete-cycle data, with loops colored by cycle index.
    Time unit: ps.
    """
    # Compute cycle indices
    cycle_indices = np.floor(t / period).astype(int)

    # ---- 1. Q(t) ----
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(t, Q_raw, 'b-', lw=1.5, alpha=0.8, label='Original Q')
    ax.plot(t, Q_fit, 'm--', lw=2.5, alpha=1.0, label=f'Fit (deg={fit_degree})')
    ax.set_xlabel('Time (ps)')
    ax.set_ylabel('Charge Q (e)')
    ax.grid(True, linestyle='--', alpha=0.6)
    ax.legend(loc='best')
    ax.set_title('Charge vs Time (complete cycles)')
    fig.tight_layout()
    fig.savefig(f"{output_prefix}_Q_t.png", dpi=300, bbox_inches='tight')
    print(f"Q(t) plot saved to {output_prefix}_Q_t.png")
    plt.close(fig)

    # ---- 2. I(t) ----
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(t, I, 'r-', lw=1.5)
    ax.set_xlabel('Time (ps)')
    ax.set_ylabel('Current I (e/ps)')
    ax.grid(True, linestyle='--', alpha=0.6)
    ax.set_title('Current vs Time (complete cycles)')
    fig.tight_layout()
    fig.savefig(f"{output_prefix}_I_t.png", dpi=300, bbox_inches='tight')
    print(f"I(t) plot saved to {output_prefix}_I_t.png")
    plt.close(fig)

    # ---- 3. V(t) ----
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(t, V, 'g-', lw=1.5)
    ax.set_xlabel('Time (ps)')
    ax.set_ylabel('Voltage V (diff)')
    ax.grid(True, linestyle='--', alpha=0.6)
    ax.set_title('Real Voltage (complete cycles)')
    fig.tight_layout()
    fig.savefig(f"{output_prefix}_V_t.png", dpi=300, bbox_inches='tight')
    print(f"V(t) plot saved to {output_prefix}_V_t.png")
    plt.close(fig)

    # ---- Helper: loop colored by cycle index ----
    def plot_colored_loop(ax, x, y, cycle_idx, cmap='viridis', title='', xlabel='', ylabel=''):
        mask = np.isfinite(x) & np.isfinite(y)
        x = x[mask]
        y = y[mask]
        cycle_idx = cycle_idx[mask]
        if len(x) < 2:
            ax.text(0.5, 0.5, 'Insufficient data', ha='center', va='center')
            return
        points = np.array([x, y]).T.reshape(-1, 1, 2)
        segments = np.concatenate([points[:-1], points[1:]], axis=1)
        colors = cycle_idx[:-1]
        norm = plt.Normalize(vmin=np.min(cycle_idx), vmax=np.max(cycle_idx))
        lc = LineCollection(segments, array=colors, cmap=cmap,
                            norm=norm, linewidth=1.5, alpha=0.8)
        ax.add_collection(lc)
        ax.autoscale()
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.grid(True, linestyle='--', alpha=0.6)
        ax.set_title(title)
        plt.colorbar(lc, ax=ax, label='Cycle Index')

    # ---- 4. IV loop ----
    fig, ax = plt.subplots(figsize=(10, 6))
    plot_colored_loop(ax, V, I, cycle_indices, cmap='viridis',
                      title='IV Hysteresis Loop (colored by cycle)',
                      xlabel='Voltage V', ylabel='Current I (e/ps)')
    fig.tight_layout()
    fig.savefig(f"{output_prefix}_IV_loop.png", dpi=300, bbox_inches='tight')
    print(f"IV loop plot saved to {output_prefix}_IV_loop.png")
    plt.close(fig)

    # ---- 5. QV loop ----
    fig, ax = plt.subplots(figsize=(10, 6))
    plot_colored_loop(ax, V, Q_raw, cycle_indices, cmap='plasma',
                      title='Q‑V Loop (colored by cycle)',
                      xlabel='Voltage V', ylabel='Charge Q (e)')
    fig.tight_layout()
    fig.savefig(f"{output_prefix}_QV_loop.png", dpi=300, bbox_inches='tight')
    print(f"QV loop plot saved to {output_prefix}_QV_loop.png")
    plt.close(fig)

    # ---- 6. GV loop ----
    mask = np.isfinite(G)
    fig, ax = plt.subplots(figsize=(10, 6))
    if np.sum(mask) > 10:
        plot_colored_loop(ax, V[mask], G[mask], cycle_indices[mask], cmap='inferno',
                          title='G‑V Loop (colored by cycle)',
                          xlabel='Voltage V', ylabel='Conductance G')
        gv_out = f"{output_prefix}_GV_data.txt"
        np.savetxt(gv_out, np.column_stack((V[mask], G[mask], phase[mask])),
                   header="Voltage\tConductance\tPhase", comments='')
        print(f"G‑V data saved to {gv_out}")
    else:
        ax.text(0.5, 0.5, 'No valid G data', ha='center', va='center')
        ax.set_xlabel('Voltage V')
        ax.set_ylabel('Conductance G')
    fig.tight_layout()
    fig.savefig(f"{output_prefix}_GV_loop.png", dpi=300, bbox_inches='tight')
    print(f"GV loop plot saved to {output_prefix}_GV_loop.png")
    plt.close(fig)

# ============================================================================
# Main program
# ============================================================================
def main():
    parser = argparse.ArgumentParser(description="Memristor analysis using original charge extraction logic.")
    parser.add_argument("--charge-file", required=True, help="Raw atomic charge file (out_charge.txt)")
    parser.add_argument("--bin-file", required=True, help="itpgcd.bin file for electrode grouping")
    parser.add_argument("--bulk-file", required=True, help="BulkOUT.dat file (x y z V_pos V_neg)")
    parser.add_argument("--dt", type=float, default=1.0, help="Time step per frame (ps)")
    parser.add_argument("--period", type=float, required=True, help="Period length (ps)")
    parser.add_argument("--start-phase", type=float, default=0.0, help="Phase at t=0 (fraction)")
    parser.add_argument("--start-frame", type=int, default=0, help="Skip first N frames (rows)")
    parser.add_argument("--savgol-window", type=int, default=51, help="Savitzky‑Golay window")
    parser.add_argument("--savgol-order", type=int, default=3, help="Savitzky‑Golay order")
    parser.add_argument("--no-smooth", action="store_true", help="Disable smoothing")
    parser.add_argument("--fit-degree", type=int, default=3, help="Polynomial degree for quarter‑segment fitting")
    parser.add_argument("--output-prefix", default="memristor", help="Output file prefix")

    parser.add_argument("--compute-switching-ratio", action="store_true", help="Compute and plot switching ratio per cycle")
    parser.add_argument("--vread-num", type=int, default=20, help="Number of read voltage points (0→Vmax)")
    parser.add_argument("--vmax", type=float, default=None, help="Maximum voltage (auto‑detect if not given)")

    parser.add_argument("--compute-cycle-energy", action="store_true", help="Compute switching charge and energy per cycle")

    args = parser.parse_args()

    # ---------- 1. Read itpgcd.bin and group ----------
    print("Reading itpgcd.bin ...")
    voltages, ids = read_itpgcd(args.bin_file)
    print(f"Read {len(voltages)} atoms")
    groups = group_by_voltage(voltages)
    print(f"Grouped into {len(groups)} groups by voltage")

    # ---------- 2. Read raw atomic charge file and compute net charge per electrode ----------
    print(f"Reading raw charge data from {args.charge_file} ...")
    charge_matrix = read_charge_file(args.charge_file, start_frame=args.start_frame)
    if charge_matrix.size == 0:
        raise RuntimeError("No charge data loaded.")
    print(f"Loaded {charge_matrix.shape[0]} frames, {charge_matrix.shape[1]} atoms")

    Q_array, t, group_labels, sorted_voltages = process_charges(
        groups, "temp_prefix", charge_matrix=charge_matrix,
        start_frame=args.start_frame, start_time=0.0, dt=args.dt
    )
    print(f"Computed {Q_array.shape[1]} electrode groups, {Q_array.shape[0]} frames")

    # Automatically select positive and negative electrodes (by voltage sign)
    if len(sorted_voltages) != 2:
        pos_groups = [v for v in sorted_voltages if v > 0]
        neg_groups = [v for v in sorted_voltages if v < 0]
        if len(pos_groups) == 0 or len(neg_groups) == 0:
            raise ValueError("Could not find both positive and negative electrode groups.")
        v_pos = max(pos_groups)
        v_neg = min(neg_groups)
        idx_pos = sorted_voltages.index(v_pos)
        idx_neg = sorted_voltages.index(v_neg)
    else:
        if sorted_voltages[0] < sorted_voltages[1]:
            idx_neg = 0
            idx_pos = 1
        else:
            idx_pos = 0
            idx_neg = 1
        v_pos = sorted_voltages[idx_pos]
        v_neg = sorted_voltages[idx_neg]

    Q_pos = Q_array[:, idx_pos]
    Q_neg = Q_array[:, idx_neg]
    Q_raw = Q_pos - Q_neg   # raw differential charge (unsmoothed)
    print(f"Using positive electrode at {v_pos:.3f} V (col {idx_pos}) and negative at {v_neg:.3f} V (col {idx_neg})")

    # ---------- 3. Read BulkOUT.dat voltage ----------
    print(f"Reading voltage from {args.bulk_file} ...")
    V = load_voltage_from_bulk(args.bulk_file)
    if len(t) != len(V):
        raise ValueError(f"Length mismatch: charge has {len(t)} frames, bulk has {len(V)} rows.")
    print(f"Total points: {len(t)}")

    # ---------- 4. Phase ----------
    phase = compute_phase(t, args.period, args.start_phase)

    # ---------- 5. Smoothing and differentiation ----------
    print("Smoothing and differentiating...")
    if args.no_smooth:
        Q_smooth, I = smooth_and_derivative(t, Q_raw, no_smooth=True)
    else:
        window = args.savgol_window
        if window % 2 == 0:
            window += 1
        if window > len(t):
            window = len(t) if len(t) % 2 == 1 else len(t)-1
        Q_smooth, I = smooth_and_derivative(t, Q_raw, window, args.savgol_order)

    # ---------- 6. Quarter-segment fitting (fit directly on raw Q_raw and obtain the complete-cycle mask) ----------
    print(f"Fitting each quarter segment (degree {args.fit_degree})...")
    Q_fit, full_cycle_mask = fit_quarter_segments(t, Q_raw, phase, args.period, fit_degree=args.fit_degree)

    # ---------- 7. Keep only complete-cycle data ----------
    t_full = t[full_cycle_mask]
    Q_raw_full = Q_raw[full_cycle_mask]
    Q_fit_full = Q_fit[full_cycle_mask]
    V_full = V[full_cycle_mask]
    I_full = I[full_cycle_mask]
    phase_full = phase[full_cycle_mask]
    G, R = compute_G_R(V_full, I_full)

    print(f"After filtering: {len(t_full)} data points in complete cycles.")

    # ---------- 8. Plotting: six separate plots, all using complete-cycle data ----------
    print("Generating separate plots (complete cycles only)...")
    plot_results(t_full, Q_raw_full, Q_fit_full, V_full, I_full, G, R, phase_full,
                 args.period, args.output_prefix, args.fit_degree)

    # ---------- 9. Switching ratio ----------
    if args.compute_switching_ratio:
        print("Extracting switching ratio (complete cycles)...")
        v_read, mean_ratio, std_ratio, ratios_matrix = extract_switching_ratio(
            t_full, V_full, I_full, args.period, args.start_phase,
            vread_num=args.vread_num, vmax=args.vmax
        )
        if ratios_matrix is not None and ratios_matrix.shape[0] > 0:
            plot_switching_ratio(v_read, ratios_matrix, args.output_prefix)
        else:
            print("No valid switching ratio data; skipping plot.")

    # ---------- 10. Switching charge and energy ----------
    if args.compute_cycle_energy:
        print("Computing switching charge and energy per cycle (complete cycles)...")
        cycles, Q_transfer, E_cycle = compute_cycle_energy_charge(t_full, V_full, I_full, args.period)
        if len(cycles) > 0:
            plot_cycle_energy_charge(cycles, Q_transfer, E_cycle, args.output_prefix)
        else:
            print("No complete cycles found; skipping energy/charge plot.")

    print("\n--- Statistics (complete cycles) ---")
    if len(t_full) > 0:
        print(f"Data points: {len(t_full)}")
        print(f"Number of complete cycles: {int((t_full[-1]-t_full[0])/args.period):.1f}")
    else:
        print("No complete cycles available.")
    print(f"Max |I|: {np.nanmax(np.abs(I_full)) if len(I_full)>0 else 0:.4e} e/ps")
    print(f"Mean G (where V≠0): {np.nanmean(G) if len(G)>0 else 0:.4e}")

if __name__ == "__main__":
    main()