# Trained YOLOv8 model files

`best.pt` is ignored by Git. Produce it with:

```bash
python training/train.py --epochs 50 --batch 8
```

The script validates the PlasticVision-BD dataset and copies the best
checkpoint to this folder automatically. If you already have a trained
checkpoint, copy it here manually and name it `best.pt`.

To deploy or update the CPU model, run `python -m training.export_onnx` from
the project directory. The exported `best.onnx` is the model used on Render.
See the [deployment and model update steps](../../README.md#free-online-demo-on-render).
