# Historical Colab outputs for the ablation experiments

Source: archived Colab notebook `pinn3d_confirm.ipynb`, saved 1 July 2026. The table transcribes the saved cell outputs. The related deposited [notebook and recovered plot data](figures_04_09_original_results.ipynb) are available locally; these are not asserted to be an identical copy of that Colab notebook. Figure numbers in the table are historical. Relative L2 values are fractions.

| Manuscript figure | Colab cell (zero-based) | Saved numerical output |
| --- | --- | --- |
| 4 | 23, A3 | Whole domain: relative L2 0.0162, maximum over time 0.0460. Expanding windows: relative L2 0.0148, maximum over time 0.0401. The maxima agree with the plotted late-time endpoints at the figure's precision. |
| 5 | 25, A4 | Maximum over time: absolute anchors 0.0532, relative anchors 0.0418. These agree with the plotted late-time endpoints at the figure's precision. |
| 6 | 19, A1 | Overall relative L2: equal weights 0.2806, balanced weights 0.0885. These are overall metrics, whereas the figure displays separate values by time. |
| 7 | 27, A5 | Overall relative L2: tanh 0.0845, sine plus adaptive mixture 0.0122. These are overall metrics. |
| 8 | 29, A6 | This Colab copy shows 0.0559 and 0.0151. The manuscript shows 0.0562 and 0.0156, also available in the separate Colab copy. |
| 9 | 31, A7 | Relative L2 and R²: soft 0.0195 and 0.99936, hard 0.0061 and 0.99994, complementary 0.1690 and 0.95239. These are overall metrics. The cell does not print elapsed times. |

The plotted points recovered from the matching image files are documented in `figures_04_09_original_results.ipynb`. The underlying historical numerical arrays for those curves were not located among the checked files and saved cell outputs.
