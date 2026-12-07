"""
Case B: power deficit -> underfrequency.

Island: 5250, 5260, 5270 (NO2) and 5510, 5560 (Bergen), only hydro generation, no converters.
With n45_2025_rightload (rebalanced) the island has about -570 MW deficit (-21 % of island load).
Branches between the area and the rest of the grid (L5231-5250, L5510-5520, T5240-5250, T5550-5560) are tripped
at t = 1 s.
  B.i  : the area stays connected to the main grid through L5510-5520 only
  B.ii : the area is fully disconnected from the main grid
  B.iii: as B.ii, with under-frequency load shedding (UFLS) in the island
"""
from islanding_common import run_case

# ---- Editable settings -----------------------------------------------------------------------------------------------
ISLAND_BUSES = ['5250', '5260', '5270', '5510', '5560'] #['5560', '5510'] #
ANGLE_REF_BUS = '5240'                     # voltage angles are plotted relative to this bus

# B.i
KEEP_CONNECTED_I = ['L5510-5520'] #['L5231-5250']
PLOT_BUSES_I = ['5510', '5520'] #[5231, 5250]            # both ends of the remaining connection
MAIN_GRID_BUSES_I = []

# B.ii and B.iii
PLOT_BUSES_II = ['5510', '5250'] #['5250', '5510'] #['5250', '5260', '5270', '5510', '5560']  #  # f, |V| and angle
MAIN_GRID_BUSES_II = ['5240']                              # f only

# UFLS (B.iii): same 10 thresholds as island_bergen.py (49.0 Hz, step 0.15 Hz) and filter T_m = 0.15 s.
# Each stage sheds STEP_FRACTION of the initial island load.
UFLS_SETTINGS = {'step_fraction': 0.025, 'T_m': 0.15}

T_END = 30

# Thesis figures: saved as separate PDFs in figures/ ('full' = \textwidth, 'half' = 0.49\textwidth)
FIG_WIDTH = 'half'
# ----------------------------------------------------------------------------------------------------------------------

if __name__ == '__main__':
    variable = 'all'      # 'i', 'ii', 'iii' or 'all'
    save = False         # True: save the thesis figures (PDF) in figures/

    if variable in ('i'):
        run_case('Case B.i: power deficit, connected through ' + ', '.join(KEEP_CONNECTED_I), ISLAND_BUSES,
                 PLOT_BUSES_I, MAIN_GRID_BUSES_I, keep_connected=KEEP_CONNECTED_I, angle_ref_bus=ANGLE_REF_BUS,
                 t_end=T_END, show=(variable == 'i'), fig_name='case_Bi' if save else None, fig_width=FIG_WIDTH)

    if variable in ('ii', 'all'):
        run_case('Case B.ii: power deficit, fully islanded', ISLAND_BUSES, PLOT_BUSES_II, MAIN_GRID_BUSES_II,
                 angle_ref_bus=ANGLE_REF_BUS, t_end=T_END, show=(variable == 'ii'),
                 fig_name='case_Bii' if save else None, fig_width=FIG_WIDTH)

    if variable in ('iii', 'all'):
        run_case('Case B.iii: power deficit, fully islanded with UFLS', ISLAND_BUSES, PLOT_BUSES_II,
                 MAIN_GRID_BUSES_II, ufls=UFLS_SETTINGS, angle_ref_bus=ANGLE_REF_BUS, t_end=T_END,
                 fig_name='case_Biii' if save else None, fig_width=FIG_WIDTH)
