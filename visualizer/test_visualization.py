"""Watch one test case from run_tests.py.

  python test_visualization.py                   lists the cases
  python test_visualization.py large_tilt        plots + animation
  python test_visualization.py noisy_sensor 3    same, with seed 3
"""
import sys

import matplotlib.pyplot as plt

from run_tests import CASES, CONTROLLERS, PARAMS, run_case, evaluate
from visualization import plot_results, animate_cartpole

if len(sys.argv) < 2 or sys.argv[1] not in CASES:
    sys.exit("Choose a case: " + ", ".join(CASES))

case = sys.argv[1]
seed = int(sys.argv[2]) if len(sys.argv) > 2 else 0

results = {}
for name, build in CONTROLLERS.items():
    controller, results[name] = run_case(build, CASES[case], seed)
    _, reasons = evaluate(*results[name], controller)
    print("FAIL" if reasons else "PASS", name, case, ", ".join(reasons))

plot_results(results, PARAMS)
anim = animate_cartpole(results, PARAMS)
plt.show()