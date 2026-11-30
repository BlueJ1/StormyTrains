"""Column names of the heat and extreme-weather inputs (build_extreme_weather.py, decision D20).

Kept apart from the builder so that the feature lists and the loader can import them
without importing the builder.
"""
HEAT, RAIN, GUST = "heat_degree_hours_24h", "rain_excess_24h_mm", "gust_excess_24h"
PARTS = [HEAT, RAIN, GUST]
EXTREME = "extreme_weather_24h"
# The two model columns: log(1 + value).
HEAT_LOG, EXTREME_LOG = f"{HEAT}_log", f"{EXTREME}_log"
FEATURES = (HEAT_LOG, EXTREME_LOG)
