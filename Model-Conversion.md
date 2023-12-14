# Introduction

In this tutorial we will learn how to convert models using the neosr [`convert.py`]() script.

Before starting, make sure you have the [dependencies installed]():

```
pip install onnx onnxruntime-gpu onnxconverter-common onnxsim
```


**General notes**:
- Not all networks can be converted to onnx at the moment. The [Dynamo based exporter](https://pytorch.org/docs/stable/onnx_dynamo.html) can solve that once it [supports ATen PixelShuffle](https://github.com/pytorch/pytorch/issues/115637).

- Some networks can only be exported using pytorch >2.1, due to recent updates into the ONNX infrastructure.

- Complex networks can take many minutes to convert. If the script looks 'stuck', just be patient.

- Although it should be safe in most situations, conversion to fp16 doesn't guarantee total precision. 

# Examples

Basic usage example:

```
python convert.py --input model.pth -net compact --output model.onnx
```
The example above will take a pytorch `compact` model and output the converted model ONNX.


Advanced usage example:

```
python convert.py --input omnisr.pth -net omnisr -s 2 -window 16 -fp16 --fulloptimization --output omnisr.onnx
```
The example above will take model `omnisr.pth` of the network `omnisr`, which was trained with upscaling ratio of 2x and window_size 16, convert to fp32 and fp16 ONNX and then optimize using [onnxsim](https://github.com/daquexian/onnx-simplifier).


# Options

Bellow are all options for `convert.py`:

Continue...