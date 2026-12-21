# Cart-Pole Controllers Testing + Visualization

## 1. Testing Testcases :
### Run all test cases :-
```bash
python run_tests.py
```
### Run a single test case (e.g. :- small_tilt) :-
```bash
python run_tests.py --case small_tilt
```
Both show PASS/FAIL and saves the trajectories as CSV in the `logs` folder.

## 2. Visualizing Testcases :
### Visualize a single test case (e.g.:- small_tilt) :-
```bash
python test_visualization.py small_tilt
```
Prints `PASS linear_mpc small_tilt` and shows the graphs and balancing animation. Run it without a name to see all cases.

## Adding more Controllers :
Till now only linear MPC is added. For more controllers or test cases, just add them to `CONTROLLERS` or `CASES` in `run_tests.py`, respectively. A controller needs to be imported there and have `reset(x0)` and `act(y)`.
