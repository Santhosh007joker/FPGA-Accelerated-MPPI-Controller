# Cart-Pole Controllers Testing + Visualization

## Run all test cases
```bash
python run_tests.py
```
## Run a single test case (eg :- small_tilt)
```bash
python run_tests.py small_tilt
```
Shows PASS/FAIL for each case and saves the trajectories as CSV in the `logs` folder.

## Visualize a single test case (eg:- small_tilt)
```bash
python test_visualization.py small_tilt
```
Prints `PASS linear_mpc small_tilt` and shows the graphs and balancing animation. Run it without a name to see all cases.

## Adding more
Till now only linear MPC is added. For more controllers or test cases, just add them to `CONTROLLERS` or `CASES` in `run_tests.py`, respectively. A controller needs to be imported there and have `reset(x0)` and `act(y)`.
