"""
Shared helpers for the islanding case study (case_A.py, case_B.py, case_C.py).

Power system: tops.ps_models.n45_2025 (loaded from this repo's src/ folder).
"""
import os
import sys
import time
import warnings
import importlib
from collections import defaultdict

import numpy as np
import matplotlib.pyplot as plt

# Use the TOPS version in this repository (not an installed copy in site-packages)
_SRC = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..', 'src'))
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

import tops.dynamic as dps
import tops.solvers as dps_sol


T_ISLAND = 1.0      # [s] time at which the island is disconnected
T_END = 10.0        # [s] simulation end time
DT = 5e-3           # [s] max step of the solver

# The run is stopped when the system has clearly collapsed (results beyond this point are not physical):
MAX_SPEED_DEV = 0.2  # [p.u.] any generator speed deviation above this (= 10 Hz) stops the simulation
MAX_VOLTAGE = 2.0    # [p.u.] any bus voltage above this stops the simulation

# HYGOV on generators dispatched at 0 MW (G3359-2 ... G3359-6) closes the gate to 0 when the main grid frequency rises,
# which makes the governor equations blow up. If True, these governors are removed (constant P_m = 0 MW instead).
# This is done on the loaded model only; n45_2025.py itself is not changed.
DROP_GOV_ON_ZERO_P_GENS = True

# ---- Thesis figures (plot_thesis) ------------------------------------------------------------------------------------
# \textwidth of the thesis (book class, 12pt, a4paper, no geometry package) = 390 pt = 13.7 cm = 5.40 in.
# Figures are made at their final printed size, so include them in LaTeX with
#   full: \includegraphics[width=\textwidth]{...}       half: \includegraphics[width=0.49\textwidth]{...}
# and the plot text then has the given font size in the PDF (thesis body text is 12 pt).
TEXTWIDTH_IN = 390 / 72.27
THESIS_FIG_FORMATS = {
    'full': {'size': (TEXTWIDTH_IN, 0.55 * TEXTWIDTH_IN), 'font': 10},
    'half': {'size': (0.49 * TEXTWIDTH_IN, 0.42 * TEXTWIDTH_IN), 'font': 8},
}
FIG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'figures')
SHOW_THESIS_FIGS = False    # True: also show the thesis figures on screen (they are always saved as PDF)


# ----------------------------------------------------------------------------------------------------------------------
# Model and topology
# ----------------------------------------------------------------------------------------------------------------------
def load_model(drop_gov_on_zero_p_gens=None):
    import tops.ps_models.n45_2025_rightload as model_data
    importlib.reload(model_data)
    model = model_data.load()

    if drop_gov_on_zero_p_gens is None:
        drop_gov_on_zero_p_gens = DROP_GOV_ON_ZERO_P_GENS
    if drop_gov_on_zero_p_gens:
        gen_table = model['generators']['GEN']
        i_name, i_p = gen_table[0].index('name'), gen_table[0].index('P')
        zero_p = {row[i_name] for row in gen_table[1:] if row[i_p] == 0}
        removed = []
        for gov_type, table in model['gov'].items():
            i_gen = table[0].index('gen')
            removed += [row[i_gen] for row in table[1:] if row[i_gen] in zero_p]
            model['gov'][gov_type] = [table[0]] + [row for row in table[1:] if row[i_gen] not in zero_p]
        if removed:
            print('Governors removed on 0 MW generators:', removed)
    return model


def find_boundary(model, island_buses):
    """Return (lines, trafos): names of all branches with exactly one end inside the island."""
    island = set(island_buses)
    boundary = {'lines': [], 'trafos': []}
    for key, table in [('lines', model['lines']), ('trafos', model['transformers'])]:
        header = table[0]
        i_name, i_from, i_to = header.index('name'), header.index('from_bus'), header.index('to_bus')
        for row in table[1:]:
            if (row[i_from] in island) != (row[i_to] in island):
                boundary[key].append(row[i_name])
    return boundary['lines'], boundary['trafos']


def scale_vsc_output(model, vsc_scale, island_buses=None):
    """
    Multiply p_ref of the named VSCs (wind / HVDC) by the given factors. Changes the loaded model only.

    If island_buses is given, the change in converter power is compensated by scaling all positive loads OUTSIDE
    the island by the same relative amount. Otherwise the slack generator would have to pick up the whole change
    and would hit its governor limit, so the system would not start in steady state.
    """
    delta_mw = 0.0
    for vsc_type, table in model['vsc'].items():
        i_name, i_p, i_s = table[0].index('name'), table[0].index('p_ref'), table[0].index('S_n')
        for row in table[1:]:
            if row[i_name] in vsc_scale:
                old = row[i_p] * row[i_s]
                row[i_p] *= vsc_scale[row[i_name]]
                delta_mw += row[i_p] * row[i_s] - old
                print('Scaled {:10s}: {:7.1f} MW -> {:7.1f} MW'.format(row[i_name], old, row[i_p] * row[i_s]))
    missing = set(vsc_scale) - {r[0] for t in model['vsc'].values() for r in t[1:]}
    if missing:
        raise ValueError('Unknown VSC names in vsc_scale: {}'.format(sorted(missing)))

    if island_buses is not None and delta_mw != 0:
        table = model['loads']
        i_bus, i_p, i_q = table[0].index('bus'), table[0].index('P'), table[0].index('Q')
        rows = [r for r in table[1:] if r[i_bus] not in island_buses and r[i_p] > 0]
        p_tot = sum(r[i_p] for r in rows)
        factor = 1 + delta_mw / p_tot
        for r in rows:
            r[i_p] *= factor
            r[i_q] *= factor
        print('Compensation: main-grid loads scaled by {:.4f} ({:+.1f} MW of {:.1f} MW)'.format(
            factor, delta_mw, p_tot))


def remove_pss(model, gen_names):
    """Remove the PSS of the given generators from the loaded model (the model file is not changed)."""
    removed = []
    for pss_type, table in model.get('pss', {}).items():
        i_gen = table[0].index('gen')
        removed += [row[i_gen] for row in table[1:] if row[i_gen] in gen_names]
        model['pss'][pss_type] = [table[0]] + [row for row in table[1:] if row[i_gen] not in gen_names]
    print('PSS removed on     :', removed)
    missing = set(gen_names) - set(removed)
    if missing:
        print('WARNING: no PSS found for', sorted(missing))


def trip_branches(ps, lines, trafos):
    """Disconnect lines and transformers (same event calls as in island_bergen.py, but by name)."""
    for name in lines:
        ps.lines['Line'].event(ps, name, 'disconnect')
    for name in trafos:
        ps.trafos['Trafo'].event(ps, name, 'disconnect')


def trip_generator(ps, gen_name):
    """
    Trip a synchronous generator. TOPS has no generator trip event, so:
      - the generator's constant admittance (X_d'') is removed from the network via y_bus_red_mod,
      - its current injection is zeroed (N_par = 0),
      - its rotor is frozen (very large H) so the disconnected machine does not run away numerically.
    """
    gen = ps.gen['GEN']
    idx = int(np.flatnonzero(gen.par['name'] == gen_name)[0])
    Y, (bus_idx, _) = gen.dyn_const_adm()
    b = gen.bus_idx_red['terminal'][idx]
    ps.y_bus_red_mod = ps.y_bus_red_mod.tolil()
    ps.y_bus_red_mod[b, b] -= Y[idx]
    ps.y_bus_red_mod = ps.y_bus_red_mod.tocsr()
    gen.par['N_par'][idx] = 0
    gen.par['H'][idx] = 1e9
    return idx


# ----------------------------------------------------------------------------------------------------------------------
# Under-frequency load shedding (same thresholds and measurement filter as island_bergen.py)
# ----------------------------------------------------------------------------------------------------------------------
class UFLS:
    """
    10 stages, thresholds 49.0, 48.85, ..., 47.65 Hz. Measured frequency is the inertia-weighted speed of the
    island generators, passed through a first-order filter with time constant T_m.
    Each stage sheds `step_fraction` of the initial load admittance at every island load bus.
    Shedding is applied through ps.y_bus_red_mod (same mechanism as island_bergen.py).
    """

    def __init__(self, ps, island_buses, step_fraction=0.05, T_m=0.15, n_stages=10, f_first=49.0, f_step=0.15):
        self.ps = ps
        self.thresholds = [f_first - f_step * k for k in range(n_stages)]
        self.tripped = [False] * n_stages
        self.step_fraction = step_fraction
        self.T_m = T_m
        self.f_meas = ps.f_n

        loads = ps.loads['Load']
        mask = np.isin(loads.par['bus'], island_buses)
        self.load_bus = loads.bus_idx_red['terminal'][mask]
        self.y_load = loads.y_load[mask]
        self.applied_stages = 0

        gen = ps.gen['GEN']
        self.gen_idx = np.flatnonzero(np.isin(gen.par['bus'], island_buses))
        self.trip_log = []

    def measured_frequency(self, x, v):
        gen = self.ps.gen['GEN']
        w = gen.par['H'][self.gen_idx] * gen.par['S_n'][self.gen_idx] * gen.par['N_par'][self.gen_idx]
        speed = gen.speed(x, v)[self.gen_idx]
        return self.ps.f_n * (1 + np.average(speed, weights=w))

    def update(self, t, x, v, dt):
        f_actual = self.measured_frequency(x, v)
        self.f_meas += dt / self.T_m * (f_actual - self.f_meas)
        for k, threshold in enumerate(self.thresholds):
            if not self.tripped[k] and self.f_meas < threshold:
                self.tripped[k] = True
                self.trip_log.append((t, k + 1, threshold))
        n_active = sum(self.tripped)
        if n_active != self.applied_stages:
            delta = (n_active - self.applied_stages) * self.step_fraction * self.y_load
            ps = self.ps
            ps.y_bus_red_mod = ps.y_bus_red_mod.tolil()
            for b, dy in zip(self.load_bus, delta):
                ps.y_bus_red_mod[b, b] -= dy
            ps.y_bus_red_mod = ps.y_bus_red_mod.tocsr()
            self.applied_stages = n_active

    def shed_mw(self, v):
        frac = self.applied_stages * self.step_fraction
        return float(np.sum(frac * self.y_load.real * np.abs(v[self.load_bus]) ** 2) * self.ps.s_n)


# ----------------------------------------------------------------------------------------------------------------------
# Measurements
# ----------------------------------------------------------------------------------------------------------------------
def island_power_balance(ps, x, v, island_buses, tripped_gens=(), shed_mw=0.0):
    """
    Active power balance of the area [MW].
      gen_mech : mechanical power of in-service synchronous generators + VSC output (wind, HVDC)
      gen_elec : electrical power of in-service synchronous generators + VSC output
      load     : consumption of the loads (P0*|V|^2 for 'Z' loads) minus UFLS shedding
      net      : gen_mech - load (> 0: surplus, < 0: deficit)
    """
    gen = ps.gen['GEN']
    g_mask = np.isin(gen.par['bus'], island_buses)
    g_mask[list(tripped_gens)] = False
    p_mech = np.sum(gen.P_m(x, v)[g_mask] * gen.par['S_n'][g_mask])
    p_elec = np.sum(gen.P_e(x, v)[g_mask])

    p_vsc = 0.0
    for mdl in getattr(ps, 'vsc', {}).values():
        m = np.isin(mdl.par['bus'], island_buses)
        p_vsc += np.sum(mdl.p_e(x, v)[m] * mdl.par['S_n'][m])

    loads = ps.loads['Load']
    l_mask = np.isin(loads.par['bus'], island_buses)
    p_load = np.sum(loads.P(x, v)[l_mask]) - shed_mw

    return {
        'gen_sync_mech': p_mech, 'gen_sync_elec': p_elec, 'gen_vsc': p_vsc,
        'gen_mech': p_mech + p_vsc, 'gen_elec': p_elec + p_vsc,
        'load': p_load, 'net': p_mech + p_vsc - p_load,
    }


def boundary_flows(ps, x, v, island_buses, names):
    """Active/reactive power flowing OUT of the island on the given boundary branches, [(name, P MW, Q Mvar)]."""
    island = set(island_buses)
    out = []
    for key, mdls in [('lines', ps.lines), ('trafos', ps.trafos)]:
        for mdl in mdls.values():
            par = mdl.par
            for i, name in enumerate(par['name']):
                if name not in names:
                    continue
                if par['from_bus'][i] in island:
                    s = mdl.s_from(x, v)[i]
                else:
                    s = mdl.s_to(x, v)[i]
                out.append((name, s.real * ps.s_n, s.imag * ps.s_n))
    order = {n: k for k, n in enumerate(names)}
    return sorted(out, key=lambda r: order[r[0]])


def bus_frequency(t, v_bus, f_n=50.0, T_filter=0.05):
    """Bus frequency [Hz] from the time derivative of the voltage angle, with a first-order filter."""
    angle = np.unwrap(np.angle(v_bus), axis=0)
    f_raw = f_n + np.gradient(angle, t, axis=0) / (2 * np.pi)
    f = np.empty_like(f_raw)
    f[0] = f_raw[0]
    for k in range(1, len(t)):
        a = (t[k] - t[k - 1]) / (T_filter + (t[k] - t[k - 1]))
        f[k] = f[k - 1] + a * (f_raw[k] - f[k - 1])
    return f


# ----------------------------------------------------------------------------------------------------------------------
# Simulation
# ----------------------------------------------------------------------------------------------------------------------
def run_case(title, island_buses, plot_buses, main_grid_buses=(), keep_connected=(), gen_trips=(),
             ufls=None, t_end=T_END, show=True, angle_ref_bus=None, vsc_scale=None, remove_pss_gens=(),
             fig_name=None, fig_width='full'):
    """
    title           : figure / printout title
    island_buses    : buses in the islanded area (boundary branches are found automatically)
    plot_buses      : buses where f, |V| and angle are plotted
    main_grid_buses : buses where only f is plotted
    keep_connected  : boundary branches that are NOT tripped (e.g. ['L3115-5430'])
    gen_trips       : list of (time, generator name)
    ufls            : None, or dict of UFLS keyword arguments (e.g. {'step_fraction': 0.05})
    angle_ref_bus   : voltage angles are plotted relative to this bus (default: first main-grid bus)
    vsc_scale       : {VSC name: factor}, scales p_ref of these converters in the loaded model
    remove_pss_gens : generators whose PSS is removed from the loaded model
    fig_name        : if given, separate thesis figures are saved as FIG_DIR/<fig_name>_<quantity>.pdf
    fig_width       : 'full' or 'half' (see THESIS_FIG_FORMATS)
    """
    print('\n' + '=' * 80 + f'\n{title}\n' + '=' * 80)
    model = load_model()
    if vsc_scale:
        scale_vsc_output(model, vsc_scale, island_buses)
    if len(remove_pss_gens):
        remove_pss(model, remove_pss_gens)
    if angle_ref_bus is None and len(main_grid_buses):
        angle_ref_bus = main_grid_buses[0]
    lines, trafos = find_boundary(model, island_buses)
    lines = [n for n in lines if n not in keep_connected]
    trafos = [n for n in trafos if n not in keep_connected]
    print('Island buses       :', list(island_buses))
    print('Tripped lines      :', lines)
    print('Tripped trafos     :', trafos)
    if keep_connected:
        print('Kept connected     :', list(keep_connected))

    ps = dps.PowerSystemModel(model=model)
    ps.init_dyn_sim()
    print('Initial max |dx/dt|: {:.2e}'.format(max(abs(ps.state_derivatives(0, ps.x_0, ps.v_0)))))

    x_0 = ps.x_0.copy()
    sol = dps_sol.ModifiedEulerDAE(ps.state_derivatives, ps.solve_algebraic, 0, x_0, t_end, max_step=DT)

    bus_names = ps.buses['name']
    all_plot = list(dict.fromkeys(list(plot_buses) + list(main_grid_buses) + ([angle_ref_bus] if angle_ref_bus else [])))
    plot_idx = {b: int(np.flatnonzero(bus_names == b)[0]) for b in all_plot}
    gen = ps.gen['GEN']
    gen_plot_idx = np.flatnonzero(np.isin(gen.par['bus'], list(plot_buses)))   # generators at the plotted buses

    ufls_obj = UFLS(ps, island_buses, **ufls) if ufls is not None else None
    pending_trips = sorted(gen_trips)
    tripped_gens = []
    islanded = False
    flows_before = None
    stop_reason = None

    res = defaultdict(list)
    t = 0.0
    t_0 = time.time()
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        while t < t_end:
            sys.stdout.write('\r%d%%' % (t / t_end * 100))

            if t > T_ISLAND and not islanded:
                islanded = True
                flows_before = (t, boundary_flows(ps, sol.y, sol.v, island_buses,
                                                  list(lines) + list(trafos) + list(keep_connected)))
                trip_branches(ps, lines, trafos)
            while pending_trips and t > pending_trips[0][0]:
                _, g = pending_trips.pop(0)
                tripped_gens.append(trip_generator(ps, g))
                print(f'\nGenerator {g} tripped at t = {t:.3f} s')

            try:
                sol.step()
            except Exception as e:  # singular matrix etc.
                stop_reason = f'solver error at t = {t:.3f} s ({type(e).__name__}: {e})'
                break
            x, v, t = sol.y, sol.v, sol.t
            if not (np.all(np.isfinite(x)) and np.all(np.isfinite(v))):
                bad = ps.state_desc[np.flatnonzero(~np.isfinite(x))[:1]] if not np.all(np.isfinite(x)) else []
                where = ' first in {}'.format('/'.join(bad[0])) if len(bad) else ''
                stop_reason = f'non-finite states/voltages at t = {t:.3f} s (simulation diverged{where})'
                break
            speed = ps.gen['GEN'].speed(x, v)
            speed[tripped_gens] = 0
            if np.max(np.abs(speed)) > MAX_SPEED_DEV or np.max(np.abs(v)) > MAX_VOLTAGE:
                k = int(np.argmax(np.abs(speed)))
                stop_reason = ('system collapsed at t = {:.3f} s (max speed deviation {:.3f} p.u. at {}, '
                               'max |V| {:.2f} p.u.)'.format(t, speed[k], ps.gen['GEN'].par['name'][k],
                                                             np.max(np.abs(v))))
                break

            if ufls_obj is not None and islanded:
                ufls_obj.update(t, x, v, DT)
            shed = ufls_obj.shed_mw(v) if ufls_obj is not None else 0.0

            res['t'].append(t)
            res['v'].append(np.array([v[plot_idx[b]] for b in all_plot]))
            i_gen = np.abs(gen.i(x, v)[gen_plot_idx])                 # p.u. on machine base
            i_gen[np.isin(gen_plot_idx, tripped_gens)] = 0.0          # tripped generator: no current
            res['i_gen'].append(i_gen)
            res['balance'].append(island_power_balance(ps, x, v, island_buses, tripped_gens, shed))
            res['shed'].append(shed)
            res['islanded'].append(islanded)

    print('\rSimulation finished in {:.1f} s (wall clock).'.format(time.time() - t_0))
    if stop_reason:
        print('NOTE: simulation stopped early:', stop_reason)

    t_arr = np.asarray(res['t'])
    v_arr = np.asarray(res['v'])
    f_arr = bus_frequency(t_arr, v_arr, ps.f_n)
    col = {b: i for i, b in enumerate(all_plot)}
    res['col'] = col          # column of each bus in v_arr / f_arr (needed by plot_thesis)
    res['gen_current'] = {'names': list(gen.par['name'][gen_plot_idx]), 'buses': list(gen.par['bus'][gen_plot_idx]),
                          'i': np.asarray(res['i_gen']).reshape(len(t_arr), len(gen_plot_idx))}

    print_summary(title, t_arr, v_arr, f_arr, col, plot_buses, main_grid_buses, res['balance'], ufls_obj, res['shed'],
                  np.asarray(res['islanded']), flows_before, keep_connected)
    plot_case(title, t_arr, v_arr, f_arr, col, plot_buses, main_grid_buses, gen_trips, stop_reason, angle_ref_bus,
              gen_current=res['gen_current'])
    if fig_name:
        plot_thesis(fig_name, t_arr, v_arr, f_arr, col, plot_buses, main_grid_buses, gen_trips, angle_ref_bus,
                    width=fig_width, gen_current=res['gen_current'])
    if show:
        plt.show()
    return t_arr, v_arr, f_arr, res


def print_summary(title, t, v, f, col, plot_buses, main_grid_buses, balance, ufls_obj, shed, islanded,
                  flows_before=None, keep_connected=()):
    def fmt(b):
        return ('gen (mech+VSC) {:9.1f} MW | load {:9.1f} MW | net {:+9.1f} MW'
                .format(b['gen_mech'], b['load'], b['net']))

    i_before = int(np.flatnonzero(~islanded)[-1])
    after = np.flatnonzero(islanded)
    print('\n--- Summary: {} ---'.format(title))
    print('Power balance before islanding  (t = {:6.3f} s): {}'.format(t[i_before], fmt(balance[i_before])))
    if flows_before is not None:
        t_f, flows = flows_before
        print('Power flow out of the island right before islanding (t = {:6.3f} s, + = export):'.format(t_f))
        for name, p, q in flows:
            tag = '  (kept connected)' if name in keep_connected else ''
            print('   {:14s} P {:+9.1f} MW | Q {:+9.1f} Mvar{}'.format(name, p, q, tag))
        print('   {:14s} P {:+9.1f} MW | Q {:+9.1f} Mvar'.format('Total', sum(r[1] for r in flows),
                                                                sum(r[2] for r in flows)))
    if len(after):
        i_after = int(after[0])
        print('Power balance right after       (t = {:6.3f} s): {}'.format(t[i_after], fmt(balance[i_after])))
    print('Power balance at end            (t = {:6.3f} s): {}'.format(t[-1], fmt(balance[-1])))

    v_abs = np.abs(v)
    vb = list(plot_buses)
    vi = [col[b] for b in vb]
    k_t, k_b = np.unravel_index(np.argmin(v_abs[:, vi]), v_abs[:, vi].shape)
    print('Lowest voltage   : {:.4f} p.u. at bus {} (t = {:.3f} s)'.format(v_abs[k_t, vi[k_b]], vb[k_b], t[k_t]))

    fb = list(dict.fromkeys(list(plot_buses) + list(main_grid_buses)))
    fi = [col[b] for b in fb]
    k_t, k_b = np.unravel_index(np.argmin(f[:, fi]), f[:, fi].shape)
    print('Lowest frequency : {:.4f} Hz at bus {} (t = {:.3f} s)'.format(f[k_t, fi[k_b]], fb[k_b], t[k_t]))
    k_t, k_b = np.unravel_index(np.argmax(f[:, fi]), f[:, fi].shape)
    print('Highest frequency: {:.4f} Hz at bus {} (t = {:.3f} s)'.format(f[k_t, fi[k_b]], fb[k_b], t[k_t]))

    if ufls_obj is not None:
        print('UFLS: {} of {} stages activated, shed at end {:.1f} MW (peak {:.1f} MW)'.format(
            ufls_obj.applied_stages, len(ufls_obj.thresholds), shed[-1], max(shed)))
        for t_trip, stage, thr in ufls_obj.trip_log:
            print('   stage {:2d} ({:.2f} Hz) at t = {:.3f} s'.format(stage, thr, t_trip))


_GEN_LINESTYLES = ['-', '--', '-.', ':']


def _gen_current_series(gen_current, bus_color):
    """[(label, data, style)] for the generator currents: colour of the bus, line style per unit at the bus."""
    if not gen_current or not len(gen_current['names']):
        return []
    series, n_at_bus = [], defaultdict(int)
    for k, (name, bus) in enumerate(zip(gen_current['names'], gen_current['buses'])):
        ls = _GEN_LINESTYLES[n_at_bus[bus] % len(_GEN_LINESTYLES)]
        n_at_bus[bus] += 1
        series.append((name, gen_current['i'][:, k], {'color': bus_color.get(bus), 'linestyle': ls}))
    return series


def plot_case(title, t, v, f, col, plot_buses, main_grid_buses, gen_trips, stop_reason, angle_ref_bus=None,
              gen_current=None):
    colors = plt.rcParams['axes.prop_cycle'].by_key()['color']
    bus_color = {b: colors[k % len(colors)] for k, b in enumerate(plot_buses)}
    i_series = _gen_current_series(gen_current, bus_color)
    n_ax = 4 if i_series else 3
    fig, axes = plt.subplots(n_ax, 1, figsize=(8, 3.3 * n_ax), sharex=True)
    v_ref = v[:, col[angle_ref_bus]] if angle_ref_bus else np.ones(len(t))
    for b in plot_buses:
        axes[0].plot(t, f[:, col[b]], label=b, color=bus_color[b])
        axes[1].plot(t, np.abs(v[:, col[b]]), label=b, color=bus_color[b])
        if b != angle_ref_bus:
            axes[2].plot(t, np.rad2deg(np.unwrap(np.angle(v[:, col[b]] * np.conj(v_ref)))), label=b,
                         color=bus_color[b])
    for name, data, style in i_series:
        axes[3].plot(t, data, label=name, **style)
    for b in main_grid_buses:
        if b in plot_buses:
            continue
        axes[0].plot(t, f[:, col[b]], linestyle='--', color='black', label=f'{b} (main grid)')

    axes[0].set_ylabel('Frequency [Hz]')
    axes[1].set_ylabel('Voltage [p.u.]')
    axes[2].set_ylabel('Voltage angle rel. to {} [deg]'.format(angle_ref_bus) if angle_ref_bus
                       else 'Voltage angle [deg]')
    if i_series:
        axes[3].set_ylabel('Generator current [p.u., machine base]')
    axes[-1].set_xlabel('Time [s]')
    for ax in axes:
        ax.axvline(T_ISLAND, color='grey', linestyle=':', linewidth=1)
        for t_trip, _ in gen_trips:
            ax.axvline(t_trip, color='red', linestyle=':', linewidth=1)
        ax.grid(True)
        ax.legend(loc='lower right', ncol=1, fontsize=8)
    fig.suptitle(title + ('\n(stopped early: diverged)' if stop_reason else ''))
    fig.tight_layout()
    return fig, axes


def _thesis_rc(font_size):
    """Matplotlib settings for thesis figures: serif Computer Modern look, sizes matching the printed figure."""
    return {
        'font.family': 'serif',
        'font.serif': ['cmr10', 'Computer Modern Roman', 'DejaVu Serif'],
        'mathtext.fontset': 'cm',
        'axes.formatter.use_mathtext': True,   # cmr10 has no unicode minus sign
        'axes.unicode_minus': False,
        'font.size': font_size,
        'axes.labelsize': font_size,
        'legend.fontsize': font_size - 1,
        'xtick.labelsize': font_size - 1,
        'ytick.labelsize': font_size - 1,
        'lines.linewidth': 1.0,
        'axes.linewidth': 0.6,
        'xtick.major.width': 0.6,
        'ytick.major.width': 0.6,
        'grid.linewidth': 0.4,
        'grid.alpha': 0.6,
        'legend.framealpha': 0.9,
        'legend.handlelength': 1.5,
        'pdf.fonttype': 42,                    # embed fonts as TrueType (searchable text in the PDF)
    }


def plot_thesis(fig_name, t, v, f, col, plot_buses, main_grid_buses=(), gen_trips=(), angle_ref_bus=None,
                width='full', fig_dir=None, show=None, t_lim=None, gen_current=None):
    """
    Save frequency, voltage magnitude, voltage angle and generator current as SEPARATE PDF figures for the thesis:
        <fig_dir>/<fig_name>_frequency.pdf, _voltage.pdf, _angle.pdf and _current.pdf
    gen_current : res['gen_current'] from run_case (generators at the plotted buses, |i| in p.u. on machine base).
                  Generators have the colour of their bus; units at the same bus differ in line style.
    No titles (use the LaTeX caption). Each bus has the same colour in all three figures.
    width : 'full' or 'half' (see THESIS_FIG_FORMATS), t_lim : optional (t_min, t_max) for the time axis.
    Returns the list of saved file paths.
    """
    fmt = THESIS_FIG_FORMATS[width]
    fig_dir = FIG_DIR if fig_dir is None else fig_dir
    show = SHOW_THESIS_FIGS if show is None else show
    os.makedirs(fig_dir, exist_ok=True)

    colors = plt.rcParams['axes.prop_cycle'].by_key()['color']
    bus_color = {b: colors[k % len(colors)] for k, b in enumerate(plot_buses)}
    v_ref = v[:, col[angle_ref_bus]] if angle_ref_bus else np.ones(len(t))

    def angle(b):
        return np.rad2deg(np.unwrap(np.angle(v[:, col[b]] * np.conj(v_ref))))

    # (file suffix, y label, [(bus, data, style)])
    quantities = [
        ('frequency', 'Frequency [Hz]',
         [(b, f[:, col[b]], {}) for b in plot_buses]
         + [(b, f[:, col[b]], {'linestyle': '--', 'color': 'black', 'label': f'Bus {b} (main grid)'})
            for b in main_grid_buses if b not in plot_buses]),
        ('voltage', 'Voltage [p.u.]', [(b, np.abs(v[:, col[b]]), {}) for b in plot_buses]),
        ('angle', r'Angle rel. to bus {} [$^\circ$]'.format(angle_ref_bus) if angle_ref_bus else r'Angle [$^\circ$]',
         [(b, angle(b), {}) for b in plot_buses if b != angle_ref_bus]),
        ('current', 'Generator current [p.u.]',
         [(name, data, dict(style, label=name)) for name, data, style in _gen_current_series(gen_current, bus_color)]),
    ]

    paths = []
    with plt.rc_context(_thesis_rc(fmt['font'])):
        for suffix, ylabel, series in quantities:
            if not series:
                continue
            fig, ax = plt.subplots(figsize=fmt['size'], layout='constrained')
            for b, data, style in series:
                kw = {'color': bus_color.get(b), 'label': f'Bus {b}'}
                kw.update(style)
                ax.plot(t, data, **kw)
            ax.axvline(T_ISLAND, color='grey', linestyle=':', linewidth=0.8)
            for t_trip, _ in gen_trips:
                ax.axvline(t_trip, color='red', linestyle=':', linewidth=0.8)
            ax.set_xlabel('Time [s]')
            ax.set_ylabel(ylabel)
            ax.set_xlim(t_lim if t_lim is not None else (0, t[-1]))
            ax.grid(True)
            ax.legend(loc='lower right', ncol=1)
            path = os.path.join(fig_dir, f'{fig_name}_{suffix}.pdf')
            fig.savefig(path)
            paths.append(path)
            if not show:
                plt.close(fig)
    print('Thesis figures saved:', ', '.join(os.path.relpath(p) for p in paths))
    return paths
