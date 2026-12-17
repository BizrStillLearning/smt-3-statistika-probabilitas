"""
Module 3 -- Continuous Distributions, Sampling Distributions & the CLT
serve_interval.py -- minimal FastAPI app for Lab 3.

POST a column of numbers and a confidence level; returns BOTH a
normal-theory confidence interval for the mean (x_bar +/- z*SE, valid by
the CLT once n is not tiny) and a percentile bootstrap interval for the
median (valid for any n, any shape). Refuses n < 10 (CLT/bootstrap both
need enough data to say anything trustworthy) with HTTP 422.

Run:  pip install -r requirements.txt
      uvicorn serve_interval:app --reload
Then: curl -X POST http://127.0.0.1:8000/interval \
        -H "Content-Type: application/json" \
        -d '{"values": [12,14,9,15,20,11,13,18,10,16,14,17], "confidence": 0.95}'

Docs UI at http://127.0.0.1:8000/docs
"""
import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from scipy import stats

MIN_N = 10
BOOTSTRAP_B = 2000

app = FastAPI(title="SuryaLog Module 3 -- Confidence Interval Service")


class Sample(BaseModel):
    values: list[float] = Field(..., description="a column of numeric measurements")
    confidence: float = Field(0.95, gt=0, lt=1, description="confidence level, e.g. 0.95")


@app.post("/interval")
def interval(sample: Sample):
    x = np.asarray(sample.values, dtype=float)
    n = len(x)
    if n < MIN_N:
        raise HTTPException(
            status_code=422,
            detail=f"need at least {MIN_N} values for a trustworthy interval "
                   f"(the CLT and the bootstrap both need enough data); got {n}")

    mean = float(x.mean())
    sd = float(x.std(ddof=1))
    se = sd / np.sqrt(n)
    z = float(stats.norm.ppf(1 - (1 - sample.confidence) / 2))
    normal_ci = (round(mean - z * se, 4), round(mean + z * se, 4))

    rng = np.random.default_rng(2025)
    boot_medians = np.array([np.median(rng.choice(x, size=n, replace=True))
                             for _ in range(BOOTSTRAP_B)])
    alpha = 1 - sample.confidence
    lo, hi = np.percentile(boot_medians, [100 * alpha / 2, 100 * (1 - alpha / 2)])

    return {
        "n": n,
        "mean_interval": {
            "method": "normal-theory (CLT), x_bar +/- z*SE",
            "point_estimate": round(mean, 4),
            "se": round(se, 4),
            "interval": normal_ci,
        },
        "median_interval": {
            "method": f"percentile bootstrap, B={BOOTSTRAP_B}",
            "point_estimate": round(float(np.median(x)), 4),
            "interval": (round(float(lo), 4), round(float(hi), 4)),
        },
        "confidence": sample.confidence,
        "note": ("Both intervals assume the values were sampled at random and "
                "(for the mean interval) that n is large enough for the CLT to "
                "have kicked in. Neither guarantees the true value is inside "
                "this specific interval -- only that the METHOD covers the "
                "truth this often, on average, over many samples."),
    }


@app.get("/")
def root():
    return {"service": "SuryaLog Module 3 confidence-interval service",
            "usage": "POST {values, confidence} to /interval",
            "docs": "/docs"}
