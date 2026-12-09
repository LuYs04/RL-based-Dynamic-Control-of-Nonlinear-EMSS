import numpy as np
import pandas as pd
import scipy.io
import os

folder_name = "Data_csv"
os.makedirs(folder_name, exist_ok=True)

data = scipy.io.loadmat("2D_look_up_tables.mat")

arrays_1d = {}
arrays_2d = {}

for key, val in data.items():
  if not key.startswith("__"):
    print(f"Found -> {key}: shape = {val.shape}")
    squeezed = np.squeeze(val)
    if squeezed.ndim == 1:
      arrays_1d[key] = squeezed
    elif squeezed.ndim == 2:
      arrays_2d[key] = squeezed

axes = list(arrays_1d.values())
for name, table in arrays_2d.items():
  row_idx = (
      np.round(axes[0], 3)
      if len(axes) >= 2 and len(axes[0]) == table.shape[0]
      else None
  )
  col_idx = (
      np.round(axes[1], 3)
      if len(axes) >= 2 and len(axes[1]) == table.shape[1]
      else None
  )

  df = pd.DataFrame(table, index=row_idx, columns=col_idx)

  # Պահում ենք CSV/Excel ֆայլ, որ կարողանաս ամբողջությամբ բացել ու նայել
  df.to_csv(f"{folder_name}/{name}_full.csv")

  # Վերցնում ենք ընդամենը 6x6 հատված (հավասարաչափ քայլերով)՝ ցույց տալու համար
  step_r = max(1, table.shape[0] // 5)
  step_c = max(1, table.shape[1] // 5)
  sample = df.iloc[::step_r, ::step_c].round(2)

  print(f"\n--- Sample 6x6 slice of {name} look-up table ---")
  print(sample)
