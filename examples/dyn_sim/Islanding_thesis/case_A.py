"""
Case A: generation surplus -> overfrequency.

Island: NO5 / Bergen area (5510, 5520, 5530, 5540, 5550, 5551, 5560), only hydro generation, no converters.
With n45_2025_rightload (rebalanced) the island has about +540 MW surplus (+24 % of island load).
The area is islanded at t = 1 s by tripping every line/transformer between the island buses and the rest of the grid
(L5120-5520, L5120-5530, L5310-5550, T5260-5510).
  A.i : no generators are tripped
  A.ii: a generator in the island is tripped (GEN_TRIPS_II)
"""
import matplotlib.pyplot as plt
from islanding_common import run_case, plot_thesis

# ---- Editable settings -----------------------------------------------------------------------------------------------
ISLAND_BUSES = ['5510', '5520', '5530', '5540', '5550', '5551', '5560']

# Optional scaling of converter output, {VSC name: factor}. Empty: n45_2025_rightload dispatch (no converters in island)
VSC_SCALE = {}

# PSS on the island generators. With PSS the island voltage follows the speed deviation (up to +-0.03 p.u.).
USE_ISLAND_PSS = True                                    # True: keep the PSS, False: remove it
ISLAND_PSS_GENS = ['G5510-1', 'G5510-2', 'G5520-1', 'G5520-2', 'G5551-1', 'G5560-1']
REMOVE_PSS = [] if USE_ISLAND_PSS else ISLAND_PSS_GENS

ANGLE_REF_BUS = '5120'                                    # voltage angles are plotted relative to this bus

# A.i
PLOT_BUSES_I = ['5520']   #['5510', '5520', '5530', '5540', '5550', '5551', '5560']   # f, |V| and angle
MAIN_GRID_BUSES_I = ['5120']                                              # f only

# A.ii
PLOT_BUSES_II = ['5520']
MAIN_GRID_BUSES_II = ['5120']
GEN_TRIPS_II = [(3.0, 'G5520-1'), (3.0, 'G5510-1')]                         # (time [s], generator)

T_END = 8

# Thesis figures: saved as separate PDFs in figures/ ('full' = \textwidth, 'half' = 0.49\textwidth)
FIG_WIDTH = 'half'
# ----------------------------------------------------------------------------------------------------------------------

if __name__ == '__main__':
    variable = 'i'      # 'i', 'ii' or 'all'
    save = True

    if variable in ('i', 'all'):
        if save == False:
            run_case('Case A.i: generation surplus', ISLAND_BUSES, PLOT_BUSES_I, MAIN_GRID_BUSES_I,
                    angle_ref_bus=ANGLE_REF_BUS, vsc_scale=VSC_SCALE, remove_pss_gens=REMOVE_PSS,
                    t_end=T_END, show=(variable == 'i'),  fig_width=FIG_WIDTH)
        if save == True:
            run_case('Case A.i: generation surplus', ISLAND_BUSES, PLOT_BUSES_I, MAIN_GRID_BUSES_I,
                        angle_ref_bus=ANGLE_REF_BUS, vsc_scale=VSC_SCALE, remove_pss_gens=REMOVE_PSS,
                        t_end=T_END, show=(variable == 'i'), fig_name='case_Ai', fig_width=FIG_WIDTH)

    if variable in ('ii', 'all'):
        trips = ', '.join(f'{g} tripped at t = {t_trip:g} s' for t_trip, g in GEN_TRIPS_II)
        if save == False:
            run_case(f'Case A.ii: generation surplus, {trips}', ISLAND_BUSES, PLOT_BUSES_II,
                    MAIN_GRID_BUSES_II, gen_trips=GEN_TRIPS_II, angle_ref_bus=ANGLE_REF_BUS, vsc_scale=VSC_SCALE,
                    remove_pss_gens=REMOVE_PSS, t_end=T_END, fig_width=FIG_WIDTH)
        if save == True:
            run_case(f'Case A.ii: generation surplus, {trips}', ISLAND_BUSES, PLOT_BUSES_II,
                    MAIN_GRID_BUSES_II, gen_trips=GEN_TRIPS_II, angle_ref_bus=ANGLE_REF_BUS, vsc_scale=VSC_SCALE,
                    remove_pss_gens=REMOVE_PSS, t_end=T_END, fig_name='case_Aii', fig_width=FIG_WIDTH)
