import argparse
from pathlib import Path
from onnxruntime.quantization import quantize_dynamic, QuantType

def main() -> None:
    parser = argparse.ArgumentParser(description="Quantize ONNX Text Encoder Model")
    parser.add_argument(
        "--input-model",
        default="outputs/harness_lm/student_onnx/student_encoder.onnx",
        help="Path to FP32 ONNX model file"
    )
    parser.add_argument(
        "--output-model",
        default="outputs/harness_lm/student_onnx/student_encoder_quantized.onnx",
        help="Path to output quantized ONNX model file"
    )
    args = parser.parse_args()

    input_path = Path(args.input_model)
    output_path = Path(args.output_model)

    if not input_path.exists():
        print(f"Error: Input model {input_path} does not exist.")
        return

    print(f"Quantizing {input_path} -> {output_path}...")
    
    quantize_dynamic(
        model_input=input_path,
        model_output=output_path,
        weight_type=QuantType.QUInt8
    )
    
    fp32_size = input_path.stat().st_size / 1e6
    quant_size = output_path.stat().st_size / 1e6
    print("Quantization complete!")
    print(f"Original FP32 size: {fp32_size:.2f} MB")
    print(f"Quantized INT8 size: {quant_size:.2f} MB")
    print(f"Size reduction: {((fp32_size - quant_size) / fp32_size) * 100:.1f}%")

if __name__ == "__main__":
    main()
