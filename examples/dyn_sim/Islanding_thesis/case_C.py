"""
Case C: near-balanced island.

Shows why islanding is hard to detect when there is no clear frequency deviation.
Island: 5310 (NO3) and 5510, 5550, 5551, 5560 (Bergen), only hydro generation, no converters.
With n45_2025_rightload (rebalanced) the island balance is about -4 MW.
The area is islanded at t = 1 s (L5310-5320, L5510-5520, T5260-5510, T5540-5550 are tripped).
"""
from islanding_common import run_case

# ---- Editable settings -----------------------------------------------------------------------------------------------
#ISLAND_BUSES = ['5310', '5510', '5550', '5551', '5560']
#PLOT_BUSES = ['5310', '5510', '5550', '5551', '5560']   # f, |V| and angle
ISLAND_BUSES = ['5120', '5230', '5231', '5240', '5250', '5260', '5270', '5510', '5520']
PLOT_BUSES = ['5120', '5230', '5231', '5240', '5250', '5260', '5270', '5510', '5520']


MAIN_GRID_BUSES = ['5320']                              # f only
ANGLE_REF_BUS = '5320'                                  # voltage angles are plotted relative to this bus

# Optional scaling of converter output, {VSC name: factor}. Empty: n45_2025_rightload dispatch (no converters in island)
VSC_SCALE = {}

T_END = 30

# Thesis figures: saved as separate PDFs in figures/ ('full' = \textwidth, 'half' = 0.49\textwidth)
FIG_WIDTH = 'full'
# ----------------------------------------------------------------------------------------------------------------------

if __name__ == '__main__':
    save = False         # True: save the thesis figures (PDF) in figures/

    run_case('Case C: near-balanced island', ISLAND_BUSES, PLOT_BUSES, MAIN_GRID_BUSES,
             angle_ref_bus=ANGLE_REF_BUS, t_end=T_END, fig_name='case_C' if save else None, fig_width=FIG_WIDTH, vsc_scale=VSC_SCALE)
