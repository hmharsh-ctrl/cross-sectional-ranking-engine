"""
AWS Glue (PySpark) point-in-time feature job - the cloud twin of feature.py.
STATUS: written, NOT executed on Spark (no Spark runtime was available while building). Differences to the
Python reference: winsorisation uses percentile_approx (tiny numeric differences) and the look-ahead
check stays in the PITGate Lambda. Compare its output with the Python features on one date before trusting it.

Job arguments: --RAW_PATH --UNIVERSE_PATH --CURATED_PATH --RUN_DATE
"""
import sys
from awsglue.utils import getResolvedOptions
from awsglue.context import GlueContext
from pyspark.context import SparkContext
from pyspark.sql import functions as F, Window

args = getResolvedOptions(sys.argv, ["RAW_PATH", "UNIVERSE_PATH", "CURATED_PATH", "RUN_DATE"])
spark = GlueContext(SparkContext.getOrCreate()).spark_session
MIN_HISTORY, MIN_ADV, MIN_NAMES = 252, 1e7, 30
FEATURES = ["mom_12_1", "mom_6_1", "mom_3m", "ret_1m", "vol_63", "downvol_63", "dist_52w_high",
            "beta_126", "volchg", "amihud", "log_adv"]

px = (spark.read.parquet(args["RAW_PATH"]).filter(F.col("date") <= F.lit(args["RUN_DATE"]).cast("date"))  # only data known on run date
      .select("date", "symbol", "close", "volume"))
uni = spark.read.option("header", True).csv(args["UNIVERSE_PATH"]).select("symbol", "sector")

w = Window.partitionBy("symbol").orderBy("date")
roll = lambda n: w.rowsBetween(-(n - 1), 0)
full = lambda n, col, expr: F.when(F.count(col).over(roll(n)) >= n, expr)           # pandas-style: need a full window

df = px.withColumn("ret", F.col("close") / F.lag("close", 1).over(w) - 1).withColumn("dvol", F.col("close") * F.col("volume"))
df = df.join(df.groupBy("date").agg(F.avg("ret").alias("mkt")), "date")              # equal-weight market proxy
df = df.withColumn("xy", F.col("ret") * F.col("mkt")).withColumn("mm", F.col("mkt") * F.col("mkt"))
n_beta = F.count("ret").over(roll(126))
cov = F.avg("xy").over(roll(126)) - F.avg("ret").over(roll(126)) * F.avg("mkt").over(roll(126))
var = F.avg("mm").over(roll(126)) - F.avg("mkt").over(roll(126)) ** 2

df = (df.withColumn("n_hist", F.count("close").over(w.rowsBetween(Window.unboundedPreceding, 0)))
      .withColumn("mom_12_1", F.lag("close", 21).over(w) / F.lag("close", 252).over(w) - 1)
      .withColumn("mom_6_1", F.lag("close", 21).over(w) / F.lag("close", 126).over(w) - 1)
      .withColumn("mom_3m", F.col("close") / F.lag("close", 63).over(w) - 1)
      .withColumn("ret_1m", F.col("close") / F.lag("close", 21).over(w) - 1)
      .withColumn("vol_63", full(63, "ret", F.stddev("ret").over(roll(63))))
      .withColumn("downvol_63", full(63, "ret", F.stddev(F.least(F.col("ret"), F.lit(0.0))).over(roll(63))))
      .withColumn("dist_52w_high", full(252, "close", F.col("close") / F.max("close").over(roll(252)) - 1))
      .withColumn("beta_126", F.when(n_beta >= 100, cov / var))
      .withColumn("adv20", full(20, "dvol", F.avg("dvol").over(roll(20))))
      .withColumn("volchg", full(120, "volume", F.avg("volume").over(roll(20)) / F.avg("volume").over(roll(120)) - 1))
      .withColumn("amihud", full(21, "ret", F.log(F.avg(F.abs(F.col("ret")) / F.when(F.col("dvol") > 0, F.col("dvol"))).over(roll(21)))))
      .withColumn("log_adv", F.log(F.when(F.col("adv20") > 0, F.col("adv20")))))

df = (df.filter((F.col("date") == F.lit(args["RUN_DATE"]).cast("date")) & (F.col("n_hist") >= MIN_HISTORY) & (F.col("adv20") >= MIN_ADV))
      .join(uni, "symbol", "left").na.fill({"sector": "Unknown"}).dropna(subset=FEATURES))
for c in FEATURES:                                                                    # NaN/inf can never reach the models
    df = df.filter(F.col(c).isNotNull() & ~F.isnan(c) & (F.abs(F.col(c)) != float("inf")))
if df.count() < MIN_NAMES:
    raise Exception("DQFail: fewer than %d eligible names on %s" % (MIN_NAMES, args["RUN_DATE"]))

wd, ws = Window.partitionBy("date"), Window.partitionBy("date", "sector")
for c in FEATURES:                                                                    # winsorise -> z -> sector-neutral -> z (per date)
    lo, hi = F.percentile_approx(c, 0.01).over(wd), F.percentile_approx(c, 0.99).over(wd)
    df = df.withColumn(c, F.least(F.greatest(F.col(c), lo), hi))
    df = df.withColumn(c, (F.col(c) - F.avg(c).over(wd)) / (F.stddev(c).over(wd) + F.lit(1e-9)))
    df = df.withColumn(c, F.col(c) - F.avg(c).over(ws))
    df = df.withColumn(c, (F.col(c) - F.avg(c).over(wd)) / (F.stddev(c).over(wd) + F.lit(1e-9)))

(df.select("date", "symbol", "sector", *FEATURES).repartition("date")
   .write.mode("overwrite").partitionBy("date").parquet(args["CURATED_PATH"]))