### valentini — crop2s (n=824)

| checkpoint | pipeline | PESQ | STOI | CSIG | CBAK | COVL | SI-SDR |
|---|---|---|---|---|---|---|---|
| noisy | noisy | 2.025 | 0.920 | 3.456 | 2.476 | 2.721 | 8.97 |
| lstm_valentini_noaug | offline | 2.828 | 0.940 | 3.913 | 3.333 | 3.377 | 17.85 |
| lstm_valentini_noaug | torch-stream | 2.673 | 0.930 | 3.763 | 3.240 | 3.216 | 16.40 |
| lstm_valentini_noaug | onnx-stream | 2.673 | 0.930 | 3.763 | 3.240 | 3.216 | 16.40 |
| lstm_valentini_noaug | legacy-app | 1.796 | 0.901 | 3.189 | 2.685 | 2.479 | 14.84 |
| lstm_valentini_aug | offline | 2.919 | 0.943 | 4.106 | 3.404 | 3.532 | 17.73 |
| lstm_valentini_aug | torch-stream | 2.675 | 0.933 | 3.874 | 3.219 | 3.278 | 15.43 |
| lstm_valentini_aug | onnx-stream | 2.675 | 0.933 | 3.871 | 3.219 | 3.277 | 15.43 |
| lstm_valentini_aug | legacy-app | 1.513 | 0.892 | 2.921 | 2.405 | 2.195 | 11.30 |
| lstm_mssnsd_noaug | offline | 2.906 | 0.941 | 3.918 | 3.381 | 3.430 | 17.60 |
| lstm_mssnsd_noaug | torch-stream | 2.717 | 0.930 | 3.728 | 3.279 | 3.225 | 16.48 |
| lstm_mssnsd_noaug | onnx-stream | 2.717 | 0.930 | 3.728 | 3.279 | 3.225 | 16.48 |
| lstm_mssnsd_noaug | legacy-app | 1.974 | 0.908 | 3.386 | 2.835 | 2.673 | 16.09 |
| lstm_mssnsd_aug | offline | 2.996 | 0.944 | 4.016 | 3.453 | 3.525 | 18.36 |
| gru_valentini_aug | offline | 2.911 | 0.943 | 3.863 | 3.403 | 3.377 | 18.01 |
| gru_mssnsd_noaug | offline | 2.920 | 0.941 | 3.954 | 3.393 | 3.456 | 17.75 |
| gru_mssnsd_aug | offline | 2.978 | 0.944 | 4.013 | 3.455 | 3.516 | 18.43 |
| app_shipped_apr2025 | offline | 2.913 | 0.938 | 3.903 | 3.381 | 3.418 | 17.89 |

### valentini — full (n=824)

| checkpoint | pipeline | PESQ | STOI | CSIG | CBAK | COVL | SI-SDR |
|---|---|---|---|---|---|---|---|
| noisy | noisy | 1.971 | 0.921 | 3.357 | 2.442 | 2.637 | 8.44 |
| lstm_valentini_noaug | offline | 2.793 | 0.943 | 4.196 | 3.379 | 3.508 | 17.59 |
| lstm_valentini_noaug | torch-stream | 2.667 | 0.935 | 4.069 | 3.300 | 3.377 | 16.29 |
| lstm_valentini_noaug | onnx-stream | 2.667 | 0.935 | 4.069 | 3.300 | 3.377 | 16.29 |
| lstm_valentini_noaug | legacy-app | 1.799 | 0.905 | 3.148 | 2.706 | 2.456 | 14.68 |
| lstm_valentini_aug | offline | 2.899 | 0.946 | 4.288 | 3.428 | 3.610 | 17.52 |
| lstm_valentini_aug | torch-stream | 2.709 | 0.938 | 4.122 | 3.270 | 3.420 | 15.45 |
| lstm_valentini_aug | onnx-stream | 2.709 | 0.938 | 4.122 | 3.270 | 3.420 | 15.45 |
| lstm_valentini_aug | legacy-app | 1.518 | 0.895 | 2.872 | 2.429 | 2.169 | 11.25 |
| lstm_mssnsd_noaug | offline | 2.885 | 0.944 | 4.237 | 3.419 | 3.585 | 17.40 |
| lstm_mssnsd_noaug | torch-stream | 2.733 | 0.936 | 4.080 | 3.335 | 3.419 | 16.42 |
| lstm_mssnsd_noaug | onnx-stream | 2.733 | 0.936 | 4.080 | 3.335 | 3.419 | 16.42 |
| lstm_mssnsd_noaug | legacy-app | 1.972 | 0.913 | 3.347 | 2.854 | 2.648 | 15.83 |
| lstm_mssnsd_aug | offline | 2.972 | 0.948 | 4.342 | 3.493 | 3.682 | 18.08 |
| lstm_mssnsd_aug | onnx-stream | 2.787 | 0.939 | 4.173 | 3.357 | 3.492 | 16.42 |
| lstm_mssnsd_aug | legacy-app | 1.997 | 0.915 | 3.377 | 2.855 | 2.674 | 15.67 |
| gru_valentini_aug | offline | 2.890 | 0.946 | 4.289 | 3.435 | 3.603 | 17.81 |
| gru_valentini_aug | onnx-stream | 2.730 | 0.939 | 4.142 | 3.314 | 3.442 | 16.10 |
| gru_mssnsd_noaug | offline | 2.893 | 0.945 | 4.263 | 3.426 | 3.601 | 17.56 |
| gru_mssnsd_noaug | onnx-stream | 2.745 | 0.936 | 4.104 | 3.346 | 3.437 | 16.52 |
| gru_mssnsd_aug | offline | 2.954 | 0.948 | 4.339 | 3.487 | 3.669 | 18.18 |
| gru_mssnsd_aug | onnx-stream | 2.803 | 0.940 | 4.192 | 3.385 | 3.510 | 16.67 |
| app_shipped_apr2025 | offline | 2.879 | 0.942 | 4.246 | 3.408 | 3.581 | 17.61 |
| app_shipped_apr2025 | onnx-stream | 2.647 | 0.927 | 4.038 | 3.267 | 3.348 | 16.29 |
| app_shipped_apr2025 | legacy-app | 2.083 | 0.912 | 3.507 | 2.901 | 2.783 | 15.63 |

### mssnsd — full (n=400)

| checkpoint | pipeline | PESQ | STOI | CSIG | CBAK | COVL | SI-SDR |
|---|---|---|---|---|---|---|---|
| noisy | noisy | 1.669 | 0.906 | 3.194 | 2.687 | 2.411 | 10.00 |
| lstm_valentini_noaug | offline | 1.840 | 0.879 | 3.261 | 2.673 | 2.533 | 7.79 |
| lstm_valentini_aug | offline | 1.426 | 0.693 | 2.749 | 2.313 | 2.041 | 2.61 |
| lstm_mssnsd_aug | offline | 1.129 | 0.438 | 1.856 | 1.806 | 1.400 | -4.44 |
| lstm_mssnsd_aug | onnx-stream | 1.125 | 0.425 | 1.815 | 1.787 | 1.377 | -4.90 |
| gru_valentini_aug | offline | 1.481 | 0.730 | 2.875 | 2.359 | 2.139 | 3.28 |
| gru_mssnsd_aug | offline | 1.142 | 0.520 | 2.126 | 1.898 | 1.552 | -2.77 |
| gru_mssnsd_aug | onnx-stream | 1.134 | 0.507 | 2.088 | 1.885 | 1.529 | -3.06 |
