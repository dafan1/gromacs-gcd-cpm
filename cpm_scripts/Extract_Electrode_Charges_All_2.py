#!/usr/bin/env python3
"""
Extract electrode charging curves (net charge vs time) and optionally plot.
Supports:
- Averaging over multiple independent runs via --multi-dir.
- Multiple ITP files to resolve atom name -> mass mapping.
- TLM fitting with optional Q_inf as free parameter (--fit-qinf).
"""

import sys
import os
import struct
import numpy as np
import argparse

try:
    import matplotlib.pyplot as plt
except ImportError:
    plt = None

# ---------- Physical constants ----------
E_CHARGE = 1.602176634e-19      # elementary charge C
NM_TO_M = 1e-9                  # nm -> m
PS_TO_S = 1e-12                 # ps -> s
AMU_TO_KG = 1.66053906660e-27   # 1 amu in kg
SIM_TO_SI_SIGMA = E_CHARGE / (NM_TO_M * PS_TO_S)  # ≈ 160.2176634
SIM_TO_SI_CAP = E_CHARGE / (AMU_TO_KG * 1000)     # ≈ 96485.33212 F/g


def convert_sigma_to_SI(sigma_sim):
    return sigma_sim * SIM_TO_SI_SIGMA

def convert_sigma_to_sim(sigma_SI):
    return sigma_SI / SIM_TO_SI_SIGMA

def convert_cap_to_SI(cap_sim):
    return cap_sim * SIM_TO_SI_CAP

def convert_cap_to_sim(cap_SI):
    return cap_SI / SIM_TO_SI_CAP


# ---------- Parse ITP and GRO ----------
def parse_itp_masses(itp_files):
    """
    Extract atom-name-to-mass mappings from multiple ITP files.
    First parse [ atomtypes ] to get type->mass, then parse [ atoms ] to get atom name->type,
    and finally merge them into an atom-name->mass dictionary. If an atom name does not appear
    in [ atoms ], try querying the name itself as a type.
    """
    masses_type = {}   # type -> mass
    atom_to_type = {}  # atom_name -> type

    for itp_file in itp_files:
        try:
            with open(itp_file, 'r') as f:
                lines = f.readlines()
        except FileNotFoundError:
            print(f"Warning: ITP file {itp_file} not found, skipping.")
            continue

        in_atomtypes = False
        in_atoms = False
        for line in lines:
            line = line.strip()
            if not line or line.startswith(';'):
                continue
            if '[ atomtypes ]' in line:
                in_atomtypes = True
                in_atoms = False
                continue
            if '[ atoms ]' in line:
                in_atoms = True
                in_atomtypes = False
                continue
            if '[' in line:  # other sections
                in_atomtypes = False
                in_atoms = False
                continue

            if in_atomtypes:
                parts = line.split()
                if len(parts) >= 4:   # type, mass, charge, ...
                    type_name = parts[0]
                    try:
                        mass = float(parts[1])
                    except ValueError:
                        continue
                    masses_type[type_name] = mass

            elif in_atoms:
                parts = line.split()
                # [ atoms ] line: nr type resnr residu atom cgnr charge ...
                if len(parts) >= 5:
                    type_name = parts[1]
                    atom_name = parts[4]
                    atom_to_type[atom_name] = type_name

    # Final mapping: first look up atom_to_type to get the type, then look up masses_type
    atom_mass = {}
    for atom_name, type_name in atom_to_type.items():
        mass = masses_type.get(type_name, 0.0)
        if mass == 0.0:
            print(f"Warning: type '{type_name}' for atom '{atom_name}' not found in [atomtypes], mass set to 0.")
        atom_mass[atom_name] = mass

    # For atom names that do not appear in [ atoms ], try querying the name directly as a type
    # This applies when the GRO file directly uses type names
    # We defer this logic to usage time, i.e., after parsing the GRO names, if no mass is found, try querying masses_type directly
    # Therefore we also return masses_type as a fallback
    return atom_mass, masses_type

def parse_gro_names(gro_file):
    names = []
    with open(gro_file, 'r') as f:
        lines = f.readlines()
    for line in lines[2:-1]:
        parts = line.split()
        if len(parts) >= 2:
            names.append(parts[1])
        else:
            names.append("")
    return names

def parse_gro_coords(gro_file):
    coords = []
    with open(gro_file, 'r') as f:
        lines = f.readlines()
    for line in lines[2:-1]:
        parts = line.split()
        if len(parts) >= 6:
            try:
                x = float(parts[3])
                y = float(parts[4])
                z = float(parts[5])
                coords.append([x, y, z])
            except (ValueError, IndexError):
                coords.append([0.0, 0.0, 0.0])
        else:
            coords.append([0.0, 0.0, 0.0])
    return np.array(coords)


def read_itpgcd(filename):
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

# ---------- Multi-directory reading and averaging ----------
def read_charge_file(filepath, start_frame=0):
    """Read a single charge file and return a (nframes, natoms) numpy array"""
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
                print(f"Warning: line {i+1} non-numeric, skipped.")
                continue
            charges.append(row)
    if not charges:
        return np.empty((0, 0))
    return np.array(charges)

def load_and_average_charges(dirs, charge_filename, start_frame=0):
    """Read same-named charge files from multiple directories and return the averaged matrix (min_frames, natoms)"""
    all_charges = []
    for d in dirs:
        fpath = os.path.join(d, charge_filename)
        data = read_charge_file(fpath, start_frame)
        if data.size == 0:
            print(f"Warning: no data in {fpath}, skipping.")
            continue
        all_charges.append(data)
    if not all_charges:
        raise RuntimeError("No valid charge data found in any directory.")
    min_frames = min(arr.shape[0] for arr in all_charges)
    all_charges = [arr[:min_frames] for arr in all_charges]
    stacked = np.stack(all_charges, axis=0)   # (ndirs, nframes, natoms)
    avg_matrix = np.mean(stacked, axis=0)      # (nframes, natoms)
    return avg_matrix

# ---------- Process charge groups (supports matrix input) ----------
def process_charges(groups, output_prefix, charge_file=None, charge_matrix=None,
                    start_frame=0, start_time=0.0, dt=1.0):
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

    outfile = f"{output_prefix}_Q_groups.txt"
    header = "# " + "  ".join([f"Q_{label}" for label in group_labels])
    np.savetxt(outfile, Q_array, fmt='%.8f', header=header, comments='')
    print(f"Electrode charging curves saved to: {outfile}")
    print(f"Total {nframes} frames, {len(indices_lists)} electrode groups.")
    print("\nElectrode group info (voltage -> atom count):")
    for v, indices in sorted_groups:
        print(f"  {v:.4f} V : {len(indices)} atoms")

    for i, label in enumerate(group_labels):
        single_file = f"{output_prefix}_Q_{label.replace(' ', '_')}.txt"
        np.savetxt(single_file, Q_array[:, i], fmt='%.8f')
        print(f"Saved {label} charge curve to: {single_file}")

    sorted_voltages = [v for v, _ in sorted_groups]
    return Q_array, times, group_labels, sorted_voltages


# ---------- Helper function: stable segment indices ----------
def get_stable_indices(nframes, stable_fraction=None, stable_start_frac=None, stable_end_frac=None):
    if stable_start_frac is not None and stable_end_frac is not None:
        start_idx = int(nframes * stable_start_frac)
        end_idx = int(nframes * stable_end_frac)
    else:
        if stable_fraction is None:
            stable_fraction = 0.2
        start_idx = int(nframes * (1 - stable_fraction))
        end_idx = nframes
    start_idx = max(0, min(start_idx, nframes))
    end_idx = max(0, min(end_idx, nframes))
    if start_idx >= end_idx:
        start_idx = 0
        end_idx = nframes
    return start_idx, end_idx


# ---------- Specific capacitance plotting and statistics ----------
def plot_specific_capacitance(times, C_sp, voltages, output_plot=None,
                              stable_start_idx=None, stable_end_idx=None,
                              geometry_results=None, masses=None, cap_unit='sim'):
    if plt is None:
        print("Error: matplotlib not installed.")
        return
    nframes = len(times)
    if nframes == 0:
        print("No frames to plot.")
        return

    if stable_start_idx is None or stable_end_idx is None:
        start = int(nframes * 0.8)
        end = nframes
    else:
        start = stable_start_idx
        end = stable_end_idx
    start = max(0, min(start, nframes))
    end = max(0, min(end, nframes))
    if start >= end:
        start = 0
        end = nframes

    if cap_unit.upper() == 'SI':
        C_plot = C_sp * SIM_TO_SI_CAP
        ylabel = r"Specific Capacitance (F/g)"
        unit_str = "F/g"
    else:
        C_plot = C_sp
        ylabel = "Specific Capacitance (e/(amu·V))"
        unit_str = "e/(amu·V)"

    fig, ax = plt.subplots(figsize=(10, 6))
    avg_values = []
    y_min, y_max = np.inf, -np.inf
    for i, v in enumerate(voltages):
        curve = C_plot[:, i]
        y_min = min(y_min, np.min(curve))
        y_max = max(y_max, np.max(curve))
    y_range = y_max - y_min if y_max > y_min else 1.0

    for i, v in enumerate(voltages):
        curve = C_plot[:, i]
        ax.plot(times, curve, label=f"U={v:.2f} V")
        stable_avg = np.mean(curve[start:end])
        avg_values.append(stable_avg)
        ax.axhline(y=stable_avg, color=ax.lines[-1].get_color(), linestyle='--', alpha=0.7,
                   label=f"avg={stable_avg:.3e} ({unit_str})")

        if geometry_results is not None and masses is not None and v in geometry_results:
            geo = geometry_results[v]
            mass = masses[i] if i < len(masses) else None
            info_text = f"U={v:.2f}V"
            if mass is not None:
                info_text += f"\nMass={mass:.1f} amu"
            info_text += f"\nArea={geo['area']:.2f} nm²"
            info_text += f"\nPore={geo['pore_size']:.3f} nm"
            info_text += f"\nDepth={geo['depth']:.2f} nm"
            x_pos = 0.75 * times[-1]
            idx = np.searchsorted(times, x_pos)
            if idx >= len(times):
                idx = -1
            y_pos = curve[idx] if idx >= 0 else curve[-1]
            offset = 0.08 * y_range * (i - (len(voltages)-1)/2)
            ax.text(x_pos, y_pos + offset, info_text, fontsize=7,
                    bbox=dict(boxstyle="round,pad=0.2", facecolor='white', alpha=0.7),
                    verticalalignment='bottom', horizontalalignment='left')

    ax.set_xlabel("Time")
    ax.set_ylabel(ylabel)
    ax.set_title("Mass-Specific Capacitance vs Time")
    ax.legend(loc='best', fontsize='small')
    ax.grid(True, linestyle='--', alpha=0.6)
    fig.tight_layout()
    if output_plot:
        plt.savefig(output_plot, dpi=300, bbox_inches='tight')
        print(f"Specific capacitance plot saved to: {output_plot}")
    else:
        plt.show()

    print(f"\n=== Stable segment average specific capacitance (frames {start}–{end}) ===")
    for i, v in enumerate(voltages):
        print(f"  Electrode {v:.3f} V : {avg_values[i]:.6e} {unit_str}")
    max_idx = np.argmax(avg_values)
    print(f"\nMaximum average specific capacitance: {avg_values[max_idx]:.6e} {unit_str} at U = {voltages[max_idx]:.3f} V")
    return avg_values


# ---------- Geometry calculation ----------
def compute_electrode_geometry(coords, ids, groups, plane_axis1, plane_axis2, normal_axis, depth_axis):
    total_centroid = np.mean(coords, axis=0)
    results = {}
    for v, indices in groups.items():
        group_coords = coords[indices]
        centroid = np.mean(group_coords, axis=0)
        max1 = np.max(group_coords[:, plane_axis1])
        min1 = np.min(group_coords[:, plane_axis1])
        max2 = np.max(group_coords[:, plane_axis2])
        min2 = np.min(group_coords[:, plane_axis2])
        area = (max1 - min1) * (max2 - min2)
        depth = np.max(group_coords[:, depth_axis]) - np.min(group_coords[:, depth_axis])
        normal_vals = group_coords[:, normal_axis]
        c_normal = centroid[normal_axis]
        mask_plus = normal_vals > c_normal
        mask_minus = normal_vals < c_normal
        if np.any(mask_plus) and np.any(mask_minus):
            pore_size = np.min(normal_vals[mask_plus]) - np.max(normal_vals[mask_minus])
        else:
            pore_size = np.nan
        results[v] = {
            'centroid': centroid,
            'area': area,
            'depth': depth,
            'pore_size': pore_size
        }
    normal_all = coords[:, normal_axis]
    c_total = total_centroid[normal_axis]
    mask_plus_all = normal_all > c_total
    mask_minus_all = normal_all < c_total
    if np.any(mask_plus_all) and np.any(mask_minus_all):
        inter_pore_gap = np.min(normal_all[mask_plus_all]) - np.max(normal_all[mask_minus_all])
    else:
        inter_pore_gap = np.nan
    return results, inter_pore_gap, total_centroid


# ---------- TLM model and fitting (supports free Q_inf) ----------
def tlm_model(t, Q_inf, tau, l_over_L):
    result = np.zeros_like(t, dtype=np.float64)
    for n in range(50):
        term1 = (2 * n + 1) ** 2
        coeff = 8.0 / (np.pi ** 2 * term1)
        exp_arg = - (np.pi ** 2 * term1 / 4.0) * (l_over_L ** 2) * t / tau
        result += coeff * np.exp(exp_arg)
    return Q_inf * (1 - result)

def fit_tlm_curve(times, Q_curve, l_over_L,
                  stable_start_idx=None, stable_end_idx=None,
                  fit_start_frac=0.1, fit_end_frac=1.0,
                  fix_qinf=True):  # New parameter, defaults to True to preserve the original behavior
    try:
        from scipy.optimize import curve_fit
    except ImportError:
        print("Warning: scipy not installed, TLM fitting skipped.")
        return np.nan, np.zeros_like(times), 0.0

    nframes = len(times)
    if stable_start_idx is None or stable_end_idx is None:
        s_start = int(nframes * 0.8)
        s_end = nframes
    else:
        s_start = stable_start_idx
        s_end = stable_end_idx
    s_start = max(0, min(s_start, nframes))
    s_end = max(0, min(s_end, nframes))
    if s_start >= s_end:
        s_start = 0
        s_end = nframes

    start_idx = int(nframes * fit_start_frac)
    end_idx = int(nframes * fit_end_frac)
    start_idx = max(0, min(start_idx, nframes))
    end_idx = max(0, min(end_idx, nframes))
    if start_idx >= end_idx:
        print("Error: fit_start_frac >= fit_end_frac, no data for fitting.")
        return np.nan, np.zeros_like(times), 0.0

    t_fit = times[start_idx:end_idx]
    Q_fit = Q_curve[start_idx:end_idx]

    if fix_qinf:
        # ----- Original logic: fix Q_inf to the stable segment mean and fit only tau -----
        Q_inf_init = np.mean(Q_curve[s_start:s_end])
        def model_fixed(t, tau):
            return tlm_model(t, Q_inf_init, tau, l_over_L)
        try:
            popt, _ = curve_fit(model_fixed, t_fit, Q_fit, p0=[1.0])
            tau_fit = popt[0]
            Q_inf_fit = Q_inf_init
            Q_fitted = tlm_model(times, Q_inf_fit, tau_fit, l_over_L)
            return tau_fit, Q_fitted, Q_inf_fit
        except Exception as e:
            print(f"TLM fitting (fixed Q_inf) failed: {e}")
            return np.nan, np.zeros_like(times), Q_inf_init
    else:
        # ----- New logic: fit Q_inf and tau simultaneously -----
        # Initial guess: use the mean of the latter half of the fitting range instead of relying on the stable segment
        mid_idx = int((start_idx + end_idx) * 0.75)   # last 25%
        Q_inf_init = np.mean(Q_curve[mid_idx:end_idx]) if end_idx > mid_idx else Q_curve[-1]
        # If the data still rises noticeably at the end, using the last value as the initial guess is safer
        if Q_curve[-1] > Q_inf_init:
            Q_inf_init = Q_curve[-1]

        def model_free(t, Q_inf, tau):
            return tlm_model(t, Q_inf, tau, l_over_L)
        p0 = [Q_inf_init, 1.0]
        # Bounds: Q_inf>=0, tau>0
        bounds = ([0.0, 0.0], [np.inf, np.inf])
        try:
            popt, _ = curve_fit(model_free, t_fit, Q_fit, p0=p0, bounds=bounds)
            Q_inf_fit, tau_fit = popt[0], popt[1]
            print(f"Fitted TLM parameters (free Q_inf): Q_inf={Q_inf_fit:.3e}, tau={tau_fit:.3f}")
            Q_fitted = tlm_model(times, Q_inf_fit, tau_fit, l_over_L)

            # Diagnostics: check whether the fitted Q_inf is much larger than the last data point
            last_Q = Q_curve[-1]
            if last_Q != 0:
                deviation = (Q_inf_fit - last_Q) / last_Q * 100
                if deviation > 20:
                    print(f"Warning: Fitted Q_inf ({Q_inf_fit:.3e}) exceeds last data point ({last_Q:.3e}) by {deviation:.1f}%. "
                          "System may not be fully relaxed; consider adjusting fit range or check model validity.")
            return tau_fit, Q_fitted, Q_inf_fit
        except Exception as e:
            print(f"TLM fitting (free Q_inf) failed: {e}")
            return np.nan, np.zeros_like(times), Q_inf_init


def plot_enhanced_charges(times, Q_array, group_labels, voltages,
                          geometry_results, l_over_L=0.5,
                          time_unit="fs", charge_unit="e",
                          output_plot=None,
                          stable_start_idx=None, stable_end_idx=None,
                          fit_start_frac=0.1, fit_end_frac=1.0,
                             fix_qinf=True):  # New parameter
    if plt is None:
        print("Error: matplotlib not installed.")
        return
    fig, ax = plt.subplots(figsize=(12, 8))
    colors = plt.cm.tab10(np.linspace(0, 1, len(group_labels)))
    for i, (label, v) in enumerate(zip(group_labels, voltages)):
        Q_raw = Q_array[:, i]
        ax.plot(times, Q_raw, 'o-', markersize=3, linewidth=1.5,
                color=colors[i], label=f"{label} (MD)")
        tau, Q_fit, Q_inf = fit_tlm_curve(times, Q_raw, l_over_L,
                                          stable_start_idx=stable_start_idx,
                                          stable_end_idx=stable_end_idx,
                                          fit_start_frac=fit_start_frac,
                                          fit_end_frac=fit_end_frac,
                                          fix_qinf=fix_qinf)
        if not np.isnan(tau):
            ax.plot(times, Q_fit, '--', linewidth=2.5, color=colors[i],
                    label=f"{label} (TLM fit, τ={tau:.3f} ps)")
            if geometry_results and v in geometry_results:
                geo = geometry_results[v]
                info_text = (
                    f"U={v:.2f}V\n"
                    f"τ = {tau:.3f} {time_unit}\n"
                    f"Q_inf = {Q_inf:.3e} e\n"
                    f"Area = {geo['area']:.2f} nm²\n"
                    f"Pore = {geo['pore_size']:.3f} nm\n"
                    f"Depth = {geo['depth']:.2f} nm"
                )
                x_pos = 0.70 * times[-1]
                y_pos = 0.85 * np.max(Q_raw) + 0.15 * np.min(Q_raw)
                ax.text(x_pos, y_pos, info_text, fontsize=8,
                        bbox=dict(boxstyle="round,pad=0.3", facecolor='white', alpha=0.7),
                        transform=ax.transData, verticalalignment='top')
    ax.set_xlabel(f"Time ({time_unit})")
    ax.set_ylabel(f"Net charge ({charge_unit})")
    ax.set_title("Electrode charging curves with TLM fits")
    ax.legend(loc='best', fontsize='small')
    ax.grid(True, linestyle='--', alpha=0.5)
    fig.tight_layout()
    if output_plot:
        plt.savefig(output_plot, dpi=300, bbox_inches='tight')
        print(f"Enhanced plot saved to: {output_plot}")
    else:
        plt.show()


# ---------- TLM conductivity calculation ----------
def compute_tlm_conductivity(times, Q_array, voltages, geometry_results,
                             stable_start_idx=None, stable_end_idx=None,
                             l_over_L=None, time_unit="ps",
                             fit_start_frac=0.1, fit_end_frac=1.0,
                          fix_qinf=True):  # New parameter
    try:
        from scipy.optimize import curve_fit
    except ImportError:
        print("Error: scipy not installed, cannot compute TLM conductivity.")
        return []
    results = []
    nframes = len(times)
    if stable_start_idx is None or stable_end_idx is None:
        s_start = int(nframes * 0.8)
        s_end = nframes
    else:
        s_start = stable_start_idx
        s_end = stable_end_idx
    s_start = max(0, min(s_start, nframes))
    s_end = max(0, min(s_end, nframes))
    if s_start >= s_end:
        s_start = 0
        s_end = nframes

    for i, v in enumerate(voltages):
        Q_raw = Q_array[:, i]
        if l_over_L is not None:
            lOL = l_over_L
        elif geometry_results and v in geometry_results:
            geo = geometry_results[v]
            pore_size = geo.get('pore_size', np.nan)
            depth = geo.get('depth', np.nan)
            if not np.isnan(pore_size) and not np.isnan(depth) and depth > 0:
                lOL = pore_size / depth
            else:
                lOL = 0.5
        else:
            lOL = 0.5

        tau, _, Q_inf = fit_tlm_curve(times, Q_raw, lOL,
                                      stable_start_idx=s_start,
                                      stable_end_idx=s_end,
                                      fit_start_frac=fit_start_frac,
                                      fit_end_frac=fit_end_frac,
                                      fix_qinf=fix_qinf)

        if geometry_results and v in geometry_results:
            geo = geometry_results[v]
            area = geo.get('area', np.nan)
            pore_size = geo.get('pore_size', np.nan)
            ell = pore_size / 2.0
        else:
            area = np.nan
            ell = np.nan
        if not np.isnan(area) and area > 0 and abs(v) > 1e-12:
            C_area = abs(Q_inf) / (abs(v) * area)
        else:
            C_area = np.nan
        if not np.isnan(C_area) and not np.isnan(ell) and not np.isnan(tau) and tau > 0:
            sigma_sim = C_area * ell / tau
            if time_unit.lower() == 'ps':
                sigma_SI = convert_sigma_to_SI(sigma_sim)
            else:
                print(f"Warning: SI conversion assumes time_unit='ps', got '{time_unit}'. Conversion may be incorrect.")
                sigma_SI = convert_sigma_to_SI(sigma_sim)
        else:
            sigma_sim = np.nan
            sigma_SI = np.nan
        results.append({
            'voltage': v,
            'Q_inf': Q_inf,
            'tau': tau,
            'area': area,
            'ell': ell,
            'l_over_L': lOL,
            'C_area': C_area,
            'sigma_sim': sigma_sim,
            'sigma_SI': sigma_SI,
        })
    return results

def save_tlm_sigma_results(results, output_prefix, time_unit="ps", sigma_unit="SI"):
    if sigma_unit.upper() == 'SI':
        sigma_label = "sigma_SI(S/m)"
        sigma_col = 'sigma_SI'
    else:
        sigma_label = f"sigma_sim(e/(V*nm*{time_unit}))"
        sigma_col = 'sigma_sim'
    outfile = f"{output_prefix}_TLM_sigma.txt"
    with open(outfile, 'w') as f:
        f.write("# TLM conductivity results: sigma = C_area * ell / tau\n")
        f.write(f"# Unit conversion: 1 e/(V·nm·ps) = {SIM_TO_SI_SIGMA:.6f} S/m\n")
        f.write("# Voltage(V)  Q_inf(e)  tau(time_unit)  Area(nm^2)  ell(nm)  l_over_L  C_area(e/(V*nm^2))  " + sigma_label + "\n")
        for r in results:
            f.write(f"{r['voltage']:.6f}  {r['Q_inf']:.6e}  {r['tau']:.6e}  "
                    f"{r['area']:.6f}  {r['ell']:.6f}  {r['l_over_L']:.6f}  "
                    f"{r['C_area']:.6e}  {r[sigma_col]:.6e}\n")
    print(f"TLM conductivity results saved to: {outfile}")
    print(f"\n=== TLM Conductivity Summary (unit: {sigma_label}) ===")
    print(f"{'Voltage (V)':>12}  {'tau':>12}  {'C_area':>14}  {'sigma':>16}")
    print("-" * 65)
    for r in results:
        tau_str = f"{r['tau']:.3e}" if not np.isnan(r['tau']) else "N/A"
        c_str = f"{r['C_area']:.3e}" if not np.isnan(r['C_area']) else "N/A"
        s_str = f"{r[sigma_col]:.3e}" if not np.isnan(r[sigma_col]) else "N/A"
        print(f"{r['voltage']:>12.3f}  {tau_str:>12}  {c_str:>14}  {s_str:>16}")
    print("-" * 65)
    return outfile

def plot_tlm_sigma(results, output_plot=None, time_unit="ps", sigma_unit="SI",
                   geometry_results=None):
    if plt is None:
        print("Error: matplotlib not installed.")
        return

    if sigma_unit.upper() == 'SI':
        sigma_col = 'sigma_SI'
        ylabel = r"$\sigma$ (S/m)"
        title = "TLM-derived Ionic Conductivity (SI units)"
    else:
        sigma_col = 'sigma_sim'
        ylabel = rf"$\sigma$ (e/(V·nm²·{time_unit}))"
        title = "TLM-derived Ionic Conductivity (simulation units)"

    voltages = [r['voltage'] for r in results]
    sigmas = [r[sigma_col] for r in results]

    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(voltages, sigmas, width=0.3, color='steelblue', alpha=0.7,
                  edgecolor='black', linewidth=1)
    ax.scatter(voltages, sigmas, color='darkred', s=60, zorder=5)

    ax.set_xlabel("Electrode Voltage (V)")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.axhline(y=0, color='gray', linestyle='--', alpha=0.5)
    ax.grid(True, linestyle='--', alpha=0.3)

    max_s = max([s for s in sigmas if not np.isnan(s)], default=1.0)
    for v, s in zip(voltages, sigmas):
        if not np.isnan(s):
            ax.text(v, s + 0.05 * max_s, f'{s:.3e}',
                    ha='center', va='bottom', fontsize=8)

    if geometry_results is not None:
        for i, v in enumerate(voltages):
            if v in geometry_results:
                geo = geometry_results[v]
                info_text = f"Area={geo['area']:.2f}\nPore={geo['pore_size']:.3f}\nDepth={geo['depth']:.2f}"
                x_pos = v - 0.15
                y_pos = sigmas[i] + 0.12 * max_s if not np.isnan(sigmas[i]) else 0.1 * max_s
                ax.text(x_pos, y_pos, info_text, fontsize=6,
                        ha='center', va='bottom',
                        bbox=dict(boxstyle="round,pad=0.2", facecolor='white', alpha=0.8))

    fig.tight_layout()
    if output_plot:
        plt.savefig(output_plot, dpi=300, bbox_inches='tight')
        print(f"TLM sigma plot saved to: {output_plot}")
    else:
        plt.show()


# ---------- Differential electrode analysis ----------
def prepare_differential_data(groups, Q_array, times, voltages_list, geometry_results=None, masses=None, tol=0.02):
    if len(groups) != 2:
        return None
    sorted_items = sorted(groups.items(), key=lambda x: x[0])
    v1, idx1 = sorted_items[0]
    v2, idx2 = sorted_items[1]
    if v1 * v2 >= 0:
        return None
    if v2 > v1:
        v_pos, idx_pos = v2, idx2
        v_neg, idx_neg = v1, idx1
    else:
        v_pos, idx_pos = v1, idx1
        v_neg, idx_neg = v2, idx2
    if geometry_results is not None:
        geo_pos = geometry_results.get(v_pos)
        geo_neg = geometry_results.get(v_neg)
        if geo_pos is None or geo_neg is None:
            return None
        for key in ['area', 'depth', 'pore_size']:
            val_pos = geo_pos.get(key)
            val_neg = geo_neg.get(key)
            if val_pos is None or val_neg is None or np.isnan(val_pos) or np.isnan(val_neg):
                return None
            if abs(val_pos - val_neg) > tol * max(abs(val_pos), abs(val_neg), 1e-12):
                return None
        geo_diff = {
            'area': (geo_pos['area'] + geo_neg['area']) / 2.0,
            'depth': (geo_pos['depth'] + geo_neg['depth']) / 2.0,
            'pore_size': (geo_pos['pore_size'] + geo_neg['pore_size']) / 2.0,
            'centroid': None,
        }
    else:
        geo_diff = None
    if masses is not None:
        try:
            idx_pos_in_list = voltages_list.index(v_pos)
            idx_neg_in_list = voltages_list.index(v_neg)
        except ValueError:
            return None
        mass_total = masses[idx_pos_in_list] + masses[idx_neg_in_list]
    else:
        mass_total = None
    try:
        pos_col = voltages_list.index(v_pos)
        neg_col = voltages_list.index(v_neg)
    except ValueError:
        return None
    Q_pos = Q_array[:, pos_col]
    Q_neg = Q_array[:, neg_col]
    Q_diff = Q_pos - Q_neg
    return {
        'Q_diff': Q_diff,
        'V_diff': v_pos - v_neg,
        'mass_total': mass_total,
        'geometry': geo_diff,
        'pos_label': f"{v_pos:.3f}V",
        'neg_label': f"{v_neg:.3f}V",
        'v_pos': v_pos,
        'v_neg': v_neg,
    }


def analyze_differential(diff_data, times, args, prefix,
                         stable_start_idx=None, stable_end_idx=None):
    if diff_data is None:
        return
    Q_diff = diff_data['Q_diff']
    V_diff = diff_data['V_diff']
    mass_total = diff_data['mass_total']
    geo = diff_data['geometry']

    if args.cap_unit.upper() == 'SI':
        cap_unit_str = "F/g"
        cap_conv = SIM_TO_SI_CAP
    else:
        cap_unit_str = "e/(amu·V)"
        cap_conv = 1.0

    nframes = len(times)
    if stable_start_idx is None or stable_end_idx is None:
        s_start = int(nframes * 0.8)
        s_end = nframes
    else:
        s_start = stable_start_idx
        s_end = stable_end_idx
    s_start = max(0, min(s_start, nframes))
    s_end = max(0, min(s_end, nframes))
    if s_start >= s_end:
        s_start = 0
        s_end = nframes

    # Specific capacitance
    if args.specific_capacitance and mass_total is not None and mass_total > 0 and V_diff > 0:
        C_diff_sim = Q_diff / (mass_total * V_diff)
        C_diff = C_diff_sim * cap_conv
        cap_out = f"{prefix}_diff_specific_capacitance.txt"
        np.savetxt(cap_out, C_diff, fmt='%.8e',
                   header=f"# Differential specific capacitance ({cap_unit_str}) for V_diff={V_diff:.6f}V")
        print(f"Differential specific capacitance saved to: {cap_out}")
        if args.plot_specific:
            if plt is not None:
                stable_avg = np.mean(C_diff[s_start:s_end])
                fig, ax = plt.subplots(figsize=(10, 6))
                ax.plot(times, C_diff, '-', linewidth=1.5, label=f"V_diff={V_diff:.2f}V")
                ax.axhline(y=stable_avg, color='r', linestyle='--',
                           label=f"avg={stable_avg:.3e} {cap_unit_str}")
                ax.set_xlabel("Time")
                ax.set_ylabel(f"Specific Capacitance ({cap_unit_str})")
                ax.set_title("Differential specific capacitance")
                ax.legend(loc='upper left')
                ax.grid(True, linestyle='--', alpha=0.6)

                info_text = f"V_diff = {V_diff:.3f} V\nTotal mass = {mass_total:.2f} amu"
                if geo is not None:
                    info_text += f"\nArea = {geo['area']:.3f} nm²\nPore = {geo['pore_size']:.3f} nm\nDepth = {geo['depth']:.3f} nm"
                ax.text(0.98, 0.98, info_text, transform=ax.transAxes,
                        fontsize=10, verticalalignment='top', horizontalalignment='right',
                        bbox=dict(boxstyle="round,pad=0.4", facecolor='white', alpha=0.8))

                fig.tight_layout()
                plot_name = args.plot_specific_output if args.plot_specific_output else "diff_specific_capacitance.png"
                if args.plot_specific_output:
                    base, ext = args.plot_specific_output.rsplit('.', 1)
                    plot_name = f"{base}_diff.{ext}"
                else:
                    plot_name = "diff_specific_capacitance.png"
                plt.savefig(plot_name, dpi=300, bbox_inches='tight')
                print(f"Differential specific capacitance plot saved to: {plot_name}")
                plt.close()

    # TLM fitting
    tau = np.nan
    Q_inf = np.nan
    l_over_L = None
    if args.fit_tlm and geo is not None:
        l_over_L = args.l_over_L
        if l_over_L is None:
            pore = geo.get('pore_size')
            depth = geo.get('depth')
            if pore is not None and depth is not None and depth > 0:
                l_over_L = pore / depth
            else:
                l_over_L = 0.5
        tau, Q_fit, Q_inf = fit_tlm_curve(times, Q_diff, l_over_L,
                                          stable_start_idx=s_start,
                                          stable_end_idx=s_end,
                                          fit_start_frac=args.fit_start_fraction,
                                          fit_end_frac=args.fit_end_fraction,
                                          fix_qinf=args.fit_qinf)  # pass the parameter through
        if not np.isnan(tau):
            print(f"Differential TLM fitting: tau = {tau:.6f} {args.time_unit}, Q_inf = {Q_inf:.6e}")
            fit_out = f"{prefix}_diff_TLM_fit.txt"
            with open(fit_out, 'w') as f:
                f.write(f"# Differential TLM fit results\n")
                f.write(f"# V_diff = {V_diff:.6f} V\n")
                f.write(f"# l_over_L = {l_over_L:.6f}\n")
                f.write(f"# tau = {tau:.6e} {args.time_unit}\n")
                f.write(f"# Q_inf = {Q_inf:.6e} e\n")
            print(f"TLM fit parameters saved to: {fit_out}")
            if args.plot:
                if plt is not None:
                    fig, ax = plt.subplots(figsize=(10,6))
                    ax.plot(times, Q_diff, '-', linewidth=1.5, label='MD (differential)')
                    ax.plot(times, Q_fit, '--', linewidth=2.5, label=f'TLM fit, τ={tau:.3f} {args.time_unit}')
                    ax.set_xlabel(f"Time ({args.time_unit})")
                    ax.set_ylabel("Differential charge (e)")
                    ax.set_title("Differential electrode charging with TLM fit")
                    ax.legend(loc='upper left')
                    ax.grid(True, linestyle='--', alpha=0.5)

                    info_text = f"V_diff = {V_diff:.3f} V\nQ_inf = {Q_inf:.3e} e\nτ = {tau:.3f} {args.time_unit}\nl/L = {l_over_L:.3f}"
                    if mass_total is not None:
                        info_text += f"\nTotal mass = {mass_total:.2f} amu"
                    if geo is not None:
                        info_text += f"\nArea = {geo['area']:.3f} nm²\nPore = {geo['pore_size']:.3f} nm\nDepth = {geo['depth']:.3f} nm"
                    ax.text(0.98, 0.98, info_text, transform=ax.transAxes,
                            fontsize=10, verticalalignment='top', horizontalalignment='right',
                            bbox=dict(boxstyle="round,pad=0.4", facecolor='white', alpha=0.8))

                    fig.tight_layout()
                    plot_name = args.output_plot if args.output_plot else "diff_charging_fit.png"
                    if args.output_plot:
                        base, ext = args.output_plot.rsplit('.', 1)
                        plot_name = f"{base}_diff.{ext}"
                    else:
                        plot_name = "diff_charging_fit.png"
                    plt.savefig(plot_name, dpi=300, bbox_inches='tight')
                    print(f"Differential charging fit plot saved to: {plot_name}")
                    plt.close()

    # Conductivity
    if args.compute_sigma_tlm and geo is not None:
        if np.isnan(tau) or np.isnan(Q_inf):
            l_over_L = args.l_over_L
            if l_over_L is None:
                pore = geo.get('pore_size')
                depth = geo.get('depth')
                if pore is not None and depth is not None and depth > 0:
                    l_over_L = pore / depth
                else:
                    l_over_L = 0.5
            tau, _, Q_inf = fit_tlm_curve(times, Q_diff, l_over_L,
                                          stable_start_idx=s_start,
                                          stable_end_idx=s_end,
                                          fit_start_frac=args.fit_start_fraction,
                                          fit_end_frac=args.fit_end_fraction,
                                          fix_qinf=args.fit_qinf)
        if not np.isnan(tau) and tau > 0 and not np.isnan(Q_inf):
            area = geo['area']
            ell = geo['pore_size'] / 2.0
            if area > 0 and V_diff != 0:
                C_area = abs(Q_inf) / (abs(V_diff) * area)
                sigma_sim = C_area * ell / tau
                if args.time_unit.lower() == 'ps':
                    sigma_SI = convert_sigma_to_SI(sigma_sim)
                else:
                    print(f"Warning: SI conversion for differential assumes time_unit='ps', got '{args.time_unit}'. Using default.")
                    sigma_SI = convert_sigma_to_SI(sigma_sim)
                sigma_out = f"{prefix}_diff_TLM_sigma.txt"
                with open(sigma_out, 'w') as f:
                    f.write("# Differential TLM conductivity\n")
                    f.write(f"V_diff (V): {V_diff:.6f}\n")
                    f.write(f"Q_inf (e): {Q_inf:.6e}\n")
                    f.write(f"tau ({args.time_unit}): {tau:.6e}\n")
                    f.write(f"Area (nm^2): {area:.6f}\n")
                    f.write(f"ell (nm): {ell:.6f}\n")
                    f.write(f"l_over_L: {l_over_L:.6f}\n")
                    f.write(f"C_area (e/(V*nm^2)): {C_area:.6e}\n")
                    if args.sigma_unit.upper() == 'SI':
                        f.write(f"sigma (S/m): {sigma_SI:.6e}\n")
                    else:
                        f.write(f"sigma (e/(V*nm*{args.time_unit})): {sigma_sim:.6e}\n")
                print(f"Differential TLM conductivity saved to: {sigma_out}")
        else:
            print("Differential TLM conductivity: fitting failed or invalid parameters.")


# ---------- Main function ----------
def main():
    parser = argparse.ArgumentParser(
        description="Extract electrode charges and optionally plot curves.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__
    )
    parser.add_argument("bin_file", help="itpgcd.bin file (base name when using --multi-dir)")
    parser.add_argument("charge_file", help="charge data file (base name when using --multi-dir)")
    parser.add_argument("prefix", nargs='?', default="electrode_charges",
                        help="output prefix (default electrode_charges)")
    parser.add_argument("--start-time", type=float, default=0.0,
                        help="starting time (default 0.0)")
    parser.add_argument("--dt", type=float, default=1.0,
                        help="time step per frame (default 1.0)")
    parser.add_argument("--time-unit", default="ps",
                        help="time unit string (default ps, used for SI conversion)")
    parser.add_argument("--charge-unit", default="e",
                        help="charge unit string (default e)")
    parser.add_argument("--start-frame", type=int, default=0,
                        help="frame index to start from (skip earlier frames, default 0)")
    parser.add_argument("--plot", action="store_true",
                        help="enable plotting (requires matplotlib)")
    parser.add_argument("--output-plot",
                        help="output plot filename (if not given, display)")

    # Multi-directory parameters
    parser.add_argument("--multi-dir", nargs='+', metavar='DIR',
                        help="list of directories containing same-named bin_file and charge_file; if provided, bin_file and charge_file are treated as base filenames, and their data will be averaged over runs")

    # Other existing parameters
    parser.add_argument("--itp", nargs='+', help="ITP files (e.g., topol.itp and *_nb.itp) containing [atomtypes] and [atoms]")
    parser.add_argument("--gro", help="GRO file for atom names (order matched to itpgcd.bin indices)")
    parser.add_argument("--specific-capacitance", action="store_true",
                        help="compute and output mass-specific capacitance (requires --itp and --gro)")
    parser.add_argument("--plot-specific", action="store_true",
                        help="plot specific capacitance curves and show stable segment averages")
    parser.add_argument("--stable-fraction", type=float, default=0.2,
                        help="fraction of last frames used for stable average (default 0.2). Overridden if --stable-start-fraction and --stable-end-fraction are given.")
    parser.add_argument("--stable-start-fraction", type=float, default=None,
                        help="start fraction of stable segment (overrides --stable-fraction)")
    parser.add_argument("--stable-end-fraction", type=float, default=None,
                        help="end fraction of stable segment (overrides --stable-fraction)")
    parser.add_argument("--plot-specific-output", default="specific_capacitance.png",
                        help="output file for specific capacitance plot")
    parser.add_argument("--cap-unit", choices=['sim', 'SI'], default='sim',
                        help="Unit for specific capacitance: 'sim' (e/(amu·V)) or 'SI' (F/g). Default: sim")

    parser.add_argument("--geometry", action="store_true",
                        help="compute electrode geometry (area, pore size, depth)")
    parser.add_argument("--plane-axis1", type=int, default=0,
                        help="first axis for plane area (default 0, x)")
    parser.add_argument("--plane-axis2", type=int, default=1,
                        help="second axis for plane area (default 1, y)")
    parser.add_argument("--normal-axis", type=int, default=2,
                        help="normal axis for pore size (default 2, z)")
    parser.add_argument("--depth-axis", type=int, default=1,
                        help="axis for pore depth (default 1, y)")

    parser.add_argument("--fit-tlm", action="store_true",
                        help="perform TLM fitting and show fitted curves on the plot")
    parser.add_argument("--l-over-L", type=float, default=None,
                        help="manually set ell/L for TLM fitting")
    parser.add_argument("--fit-start-fraction", type=float, default=0.1,
                        help="Fraction of total frames from which to start fitting (default 0.1)")
    parser.add_argument("--fit-end-fraction", type=float, default=1.0,
                        help="Fraction of total frames at which to end fitting (default 1.0, i.e., end of data)")

    parser.add_argument("--compute-sigma-tlm", action="store_true",
                        help="compute TLM conductivity from fitted tau and geometry (implies --fit-tlm)")
    parser.add_argument("--sigma-unit", choices=['SI', 'sim'], default='SI',
                        help="output unit for conductivity: 'SI' (S/m) or 'sim' (simulation units, default: SI)")

    parser.add_argument("--combine-diff", action="store_true",
                        help="If exactly two electrodes with opposite polarities and similar geometry, combine them as differential pair.")
    parser.add_argument("--diff-tolerance", type=float, default=0.02,
                        help="Relative tolerance for comparing geometry parameters when combining differential electrodes (default 0.02, i.e., 2%%)")

    # New parameter: allow Q_inf as a free fitting parameter
    parser.add_argument("--fit-qinf", action="store_true",
                        help="Allow Q_inf (Qmax) to be a free fitting parameter in TLM. "
                             "If not set, Q_inf is fixed to the stable-segment average (default).")

    args = parser.parse_args()

    if args.compute_sigma_tlm:
        args.fit_tlm = True

    # Handle the bin_file path
    if args.multi_dir:
        bin_path = os.path.join(args.multi_dir[0], args.bin_file)
    else:
        bin_path = args.bin_file

    print("Reading itpgcd.bin ...")
    voltages, ids = read_itpgcd(bin_path)
    print(f"Read {len(voltages)} atoms")

    groups = group_by_voltage(voltages)
    print(f"Grouped into {len(groups)} groups by voltage")

    # Get the charge matrix
    if args.multi_dir:
        print(f"Loading and averaging charge files from {len(args.multi_dir)} directories ...")
        avg_charge_matrix = load_and_average_charges(
            args.multi_dir, args.charge_file, start_frame=args.start_frame
        )
        Q_array, times, labels, sorted_voltages = process_charges(
            groups, args.prefix,
            charge_matrix=avg_charge_matrix,
            start_time=args.start_time, dt=args.dt
        )
    else:
        Q_array, times, labels, sorted_voltages = process_charges(
            groups, args.prefix,
            charge_file=args.charge_file,
            start_frame=args.start_frame,
            start_time=args.start_time, dt=args.dt
        )

    # Stable segment
    nframes = len(times)
    stable_start_idx, stable_end_idx = get_stable_indices(
        nframes,
        stable_fraction=args.stable_fraction,
        stable_start_frac=args.stable_start_fraction,
        stable_end_frac=args.stable_end_fraction
    )
    print(f"Stable segment used for averages: frames {stable_start_idx}–{stable_end_idx} (out of {nframes})")

    # Geometry
    geometry_results = None
    inter_pore_gap = None
    if args.geometry or args.fit_tlm or args.compute_sigma_tlm:
        if args.gro is None:
            print("Error: --geometry (or TLM fitting) requires --gro file for coordinates.")
            sys.exit(1)
        gro_path = args.gro
        if args.multi_dir and not os.path.exists(gro_path):
            gro_path = os.path.join(args.multi_dir[0], args.gro)
            print(f"Using GRO file from first multi-dir: {gro_path}")
        print("Computing electrode geometry...")
        coords = parse_gro_coords(gro_path)
        if max(ids) >= len(coords):
            print(f"Error: max atom index ({max(ids)}) exceeds GRO atom count ({len(coords)}).")
            sys.exit(1)
        geometry_results, inter_pore_gap, total_centroid = compute_electrode_geometry(
            coords, ids, groups,
            args.plane_axis1, args.plane_axis2,
            args.normal_axis, args.depth_axis
        )
        geo_file = f"{args.prefix}_geometry.txt"
        with open(geo_file, 'w') as f:
            f.write("# Electrode geometry calculated from GRO coordinates\n")
            f.write(f"# Total centroid (all electrode atoms): {total_centroid[0]:.6f}  {total_centroid[1]:.6f}  {total_centroid[2]:.6f}\n")
            f.write("# Voltage(V)  Centroid_x  Centroid_y  Centroid_z  Area  Depth  Pore_size(per_group)\n")
            sorted_items = sorted(geometry_results.items(), key=lambda x: x[0])
            for v, data in sorted_items:
                c = data['centroid']
                f.write(f"{v:.6f}  {c[0]:.6f}  {c[1]:.6f}  {c[2]:.6f}  {data['area']:.6f}  {data['depth']:.6f}  {data['pore_size']:.6f}\n")
        print(f"Geometry data saved to: {geo_file}")
        print("Per-group geometry:")
        for v, data in sorted_items:
            print(f"  {v:.3f} V: area={data['area']:.4f}, depth={data['depth']:.4f}, pore_size={data['pore_size']:.4f}")

    # Specific capacitance (supports multiple ITP files)
    masses = None
    if args.specific_capacitance:
        if args.itp is None or args.gro is None:
            print("Error: --specific-capacitance requires both --itp and --gro.")
            sys.exit(1)
        # Handle ITP file paths
        itp_paths = []
        for fname in args.itp:
            if args.multi_dir and not os.path.exists(fname):
                itp_paths.append(os.path.join(args.multi_dir[0], fname))
            else:
                itp_paths.append(fname)
        gro_path = args.gro
        if args.multi_dir and not os.path.exists(gro_path):
            gro_path = os.path.join(args.multi_dir[0], args.gro)
            print(f"Using GRO file from first multi-dir: {gro_path}")

        # Parse the masses
        atom_mass_dict, masses_type_dict = parse_itp_masses(itp_paths)
        if not atom_mass_dict and not masses_type_dict:
            print(f"Error: Could not parse any ITP files.")
            sys.exit(1)

        # Read atom names from the GRO file
        atom_names = parse_gro_names(gro_path)
        if not atom_names:
            print(f"Error: Could not read atom names from {gro_path}.")
            sys.exit(1)
        n_atoms_gro = len(atom_names)
        if max(ids) >= n_atoms_gro:
            print(f"Warning: some electrode indices exceed GRO atom count.")

        # For each GRO atom name, look up the mass (check atom_mass_dict first; if not found, try querying masses_type_dict with the name directly as a type)
        def get_mass(atom_name):
            mass = atom_mass_dict.get(atom_name, 0.0)
            if mass == 0.0:
                mass = masses_type_dict.get(atom_name, 0.0)
                if mass != 0.0:
                    print(f"Info: atom '{atom_name}' mass found directly in [atomtypes] (not via [atoms]).")
            return mass

        sorted_groups = sorted(groups.items(), key=lambda x: x[0])
        masses = []
        for v, indices in sorted_groups:
            total_mass = 0.0
            for idx in indices:
                if idx < n_atoms_gro:
                    name = atom_names[idx]
                    mass = get_mass(name)
                    if mass == 0.0:
                        print(f"Warning: atom {idx} name '{name}' mass not found, using 0.0")
                    total_mass += mass
                else:
                    print(f"Warning: atom index {idx} out of GRO range.")
            masses.append(total_mass)

        print("\nElectrode group masses (amu):")
        for v, m in zip(sorted_voltages, masses):
            print(f"  {v:.4f} V : {m:.4f} amu")
        mass_out = f"{args.prefix}_electrode_masses.txt"
        with open(mass_out, 'w') as f:
            f.write("# Voltage(V)   Mass(amu)\n")
            for v, m in zip(sorted_voltages, masses):
                f.write(f"{v:.6f}   {m:.6f}\n")
        print(f"Electrode masses saved to: {mass_out}")

        # Compute specific capacitance
        C_sp_sim = np.zeros_like(Q_array)
        for i, (v, m) in enumerate(zip(sorted_voltages, masses)):
            if abs(v) < 1e-12 or m == 0.0:
                C_sp_sim[:, i] = 0.0
            else:
                C_sp_sim[:, i] = abs(Q_array[:, i] / (m * abs(v)))

        if args.cap_unit.upper() == 'SI':
            C_sp_out = C_sp_sim * SIM_TO_SI_CAP
            unit_str = "F/g"
        else:
            C_sp_out = C_sp_sim
            unit_str = "e/(amu·V)"
        cap_out = f"{args.prefix}_specific_capacitance.txt"
        header_cap = "# " + "  ".join([f"Csp_{v:.3f}V({unit_str})" for v in sorted_voltages])
        np.savetxt(cap_out, C_sp_out, fmt='%.8e', header=header_cap, comments='')
        print(f"Specific capacitance ({unit_str}) saved to: {cap_out}")

        spec_q = Q_array / np.array(masses)
        sq_out = f"{args.prefix}_specific_charge.txt"
        header_sq = "# " + "  ".join([f"Q/m_{v:.3f}V" for v in sorted_voltages])
        np.savetxt(sq_out, spec_q, fmt='%.8e', header=header_sq, comments='')
        print(f"Specific charge (e/amu) saved to: {sq_out}")

        if args.plot_specific:
            if plt is None:
                print("Error: matplotlib not installed, cannot plot specific capacitance.")
            else:
                plot_specific_capacitance(times, C_sp_sim, sorted_voltages,
                                          output_plot=args.plot_specific_output,
                                          stable_start_idx=stable_start_idx,
                                          stable_end_idx=stable_end_idx,
                                          geometry_results=geometry_results,
                                          masses=masses,
                                          cap_unit=args.cap_unit)

    # Prepare differential electrode data
    diff_data = None
    if args.combine_diff:
        geo_for_diff = geometry_results if (args.geometry or args.fit_tlm or args.compute_sigma_tlm) else None
        masses_for_diff = masses if args.specific_capacitance else None
        diff_data = prepare_differential_data(
            groups, Q_array, times, sorted_voltages,
            geometry_results=geo_for_diff,
            masses=masses_for_diff,
            tol=args.diff_tolerance
        )
        if diff_data is not None:
            print("\n=== Differential electrode pair detected and combined ===")
            print(f"  Positive electrode: {diff_data['v_pos']:.4f} V")
            print(f"  Negative electrode: {diff_data['v_neg']:.4f} V")
            print(f"  Differential voltage: {diff_data['V_diff']:.4f} V")
            if diff_data['mass_total'] is not None:
                print(f"  Total mass: {diff_data['mass_total']:.4f} amu")
            if diff_data['geometry'] is not None:
                print(f"  Average area: {diff_data['geometry']['area']:.4f} nm²")
                print(f"  Average pore size: {diff_data['geometry']['pore_size']:.4f} nm")
                print(f"  Average depth: {diff_data['geometry']['depth']:.4f} nm")
            diff_Q_out = f"{args.prefix}_diff_Q.txt"
            np.savetxt(diff_Q_out, diff_data['Q_diff'], fmt='%.8e',
                       header=f"# Differential charge (Q_pos - Q_neg) for V_diff = {diff_data['V_diff']:.6f} V")
            print(f"Differential charge curve saved to: {diff_Q_out}")
        else:
            print("Info: Differential combination not applicable (conditions not met).")

    # TLM fitting and plotting (original electrodes)
    if args.plot:
        if args.fit_tlm:
            if args.l_over_L is not None:
                l_over_L = args.l_over_L
            else:
                if geometry_results is None and args.gro is not None:
                    print("Computing geometry for TLM fit (auto)...")
                    gro_path = args.gro
                    if args.multi_dir and not os.path.exists(gro_path):
                        gro_path = os.path.join(args.multi_dir[0], args.gro)
                    coords = parse_gro_coords(gro_path)
                    if max(ids) < len(coords):
                        geometry_results, inter_pore_gap, _ = compute_electrode_geometry(
                            coords, ids, groups,
                            args.plane_axis1, args.plane_axis2,
                            args.normal_axis, args.depth_axis
                        )
                    else:
                        print("Warning: cannot compute geometry, using default l_over_L=0.5")
                        geometry_results = None
                if geometry_results is not None:
                    pore_sizes = [data['pore_size'] for data in geometry_results.values() if not np.isnan(data['pore_size'])]
                    depths = [data['depth'] for data in geometry_results.values() if not np.isnan(data['depth'])]
                    if pore_sizes and depths:
                        l_over_L = np.mean(pore_sizes) / np.mean(depths)
                        print(f"Auto-calculated l_over_L = {l_over_L:.4f}")
                    else:
                        l_over_L = 0.5
                        print("Using default l_over_L = 0.5")
                else:
                    l_over_L = 0.5
                    print("Using default l_over_L = 0.5")
            plot_enhanced_charges(
                times, Q_array, labels, sorted_voltages,
                geometry_results=geometry_results,
                l_over_L=l_over_L,
                time_unit=args.time_unit,
                charge_unit=args.charge_unit,
                output_plot=args.output_plot if args.output_plot else "enhanced_charges.png",
                stable_start_idx=stable_start_idx,
                stable_end_idx=stable_end_idx,
                fit_start_frac=args.fit_start_fraction,
                fit_end_frac=args.fit_end_fraction,
                fix_qinf=args.fit_qinf  # pass the parameter through
            )
        else:
            if plt is None:
                print("Error: --plot requested but matplotlib not installed.")
                sys.exit(1)
            # The simple plotting function is not defined, but we could use the original plot_charges (if it existed); for simplicity this is skipped here, though basic plotting can still be called
            # Here we reuse plot_enhanced_charges without fitting and directly plot the raw curves
            # Alternatively, implement a simple plot_charges. Since the original script has no plot_charges, we temporarily call plot_enhanced_charges with l_over_L set to 0.5 and no fitted curves shown
            # In fact we could control whether to fit inside plot_enhanced_charges via the fit_tlm parameter, but to keep it simple, if --plot is used alone we plot the raw curves.
            # We define a simple plotting function here
            def plot_simple_charges(times, Q_array, labels, time_unit, charge_unit, output_plot):
                if plt is None:
                    return
                fig, ax = plt.subplots(figsize=(10,6))
                for i, label in enumerate(labels):
                    ax.plot(times, Q_array[:, i], label=label)
                ax.set_xlabel(f"Time ({time_unit})")
                ax.set_ylabel(f"Net charge ({charge_unit})")
                ax.set_title("Electrode charging curves")
                ax.legend()
                ax.grid(True, linestyle='--', alpha=0.5)
                fig.tight_layout()
                if output_plot:
                    plt.savefig(output_plot, dpi=300, bbox_inches='tight')
                    print(f"Plot saved to: {output_plot}")
                else:
                    plt.show()
            plot_simple_charges(times, Q_array, labels, args.time_unit, args.charge_unit, args.output_plot)

    # TLM conductivity calculation (original electrodes)
    if args.compute_sigma_tlm:
        if args.l_over_L is not None:
            l_over_L = args.l_over_L
        else:
            if geometry_results is not None:
                pore_sizes = [data['pore_size'] for data in geometry_results.values() if not np.isnan(data['pore_size'])]
                depths = [data['depth'] for data in geometry_results.values() if not np.isnan(data['depth'])]
                if pore_sizes and depths:
                    l_over_L = np.mean(pore_sizes) / np.mean(depths)
                else:
                    l_over_L = 0.5
            else:
                l_over_L = 0.5
        tlm_results = compute_tlm_conductivity(
            times, Q_array, sorted_voltages, geometry_results,
            stable_start_idx=stable_start_idx,
            stable_end_idx=stable_end_idx,
            l_over_L=l_over_L,
            time_unit=args.time_unit,
            fit_start_frac=args.fit_start_fraction,
            fit_end_frac=args.fit_end_fraction,
            fix_qinf=args.fit_qinf  # pass the parameter through
        )
        if tlm_results:
            save_tlm_sigma_results(tlm_results, args.prefix,
                                   time_unit=args.time_unit,
                                   sigma_unit=args.sigma_unit)
            plot_output = args.output_plot
            if plot_output:
                if '.' in plot_output:
                    plot_output = plot_output.rsplit('.', 1)[0] + '_sigma.' + plot_output.rsplit('.', 1)[1]
                else:
                    plot_output = plot_output + '_sigma.png'
            else:
                plot_output = f"{args.prefix}_TLM_sigma.png"
            plot_tlm_sigma(tlm_results, output_plot=plot_output,
                          time_unit=args.time_unit,
                          sigma_unit=args.sigma_unit,
                          geometry_results=geometry_results)

    # Full differential electrode analysis
    if diff_data is not None:
        analyze_differential(diff_data, times, args, args.prefix,
                             stable_start_idx=stable_start_idx,
                             stable_end_idx=stable_end_idx)


if __name__ == "__main__":
    main()