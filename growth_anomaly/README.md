# lightweight-growth-ad

Phenology-aware, label-free growth anomaly detection framework (CPU-only).

## Run
```bash
cd /home/mahdi/RS/Thesis/.scratch/lightweight-growth-ad
/home/mahdi/micromamba/envs/geo/bin/python -X utf8 run.py --smoke
/home/mahdi/micromamba/envs/geo/bin/python -X utf8 run.py --full
```

## Tests
```bash
/home/mahdi/micromamba/envs/geo/bin/python -X utf8 -m pytest tests/ -q
```

## Outputs
`outputs/report_smoke.json`, `outputs/report_full.json`, progress jsonl.