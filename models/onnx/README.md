# ONNX Models Directory (`models/onnx/`)

วางไฟล์ `onnx_manifest.json` และ `fold_*.onnx` จาก Drive ลงในโฟลเดอร์ที่เตรียมไว้ตามนี้:

```text
models/onnx/
├── day_night_dl/
│   └── temporal_ir_net/
│       ├── exp_2km_full_ecmwf_Air4Thai_day_pm25/
│       └── exp_2km_full_ecmwf_Air4Thai_night_pm25/
└── dl_v2/
    ├── ir_pinball/
    │   ├── exp_2km_full_ecmwf_Air4Thai_day_pm25/
    │   └── exp_2km_full_ecmwf_Air4Thai_night_pm25/
    ├── ir_hybrid/
    │   ├── exp_2km_full_ecmwf_Air4Thai_day_pm25/
    │   └── exp_2km_full_ecmwf_Air4Thai_night_pm25/
    └── st_sat_gnn/
        ├── exp_2km_full_ecmwf_air4thai_day_pm25/
        └── exp_2km_full_ecmwf_air4thai_night_pm25/
```

หมายเหตุ: ถ้าชื่อโฟลเดอร์ `exp_*` ใน Drive ต่างออกไปเล็กน้อยสามารถวางไว้ใต้โฟลเดอร์โมเดล (`ir_pinball/`, `ir_hybrid/`, `temporal_ir_net/`, `st_sat_gnn/`) ได้เลย ระบบจะอ่าน metadata (`feature_set`, `resolution`, `regime`, `pollutant`, `provider`) จาก `onnx_manifest.json` โดยอัตโนมัติครับ
