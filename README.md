# inflation-model-mms

Discrete-time dynamical system model to investigate the effects of inflation on Malaysian university students.

## Running

### With `uv`

```sh
uv run src/main.py
```

### With `pip`

```sh
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python src/main.py
```

## Configuration & Output

- Edit [scenarios.toml](scenarios.toml) to configure model parameters and inflation shock scenarios.
- Running `src/main.py` prints summary metrics to the terminal and saves plots to `plots/`.
