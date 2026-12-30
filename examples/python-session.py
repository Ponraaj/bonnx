"""Zero-dependency Python SDK example using Runtime, Session, and Tensor.empty.

Install: pip install bonnx
Run:     python3 examples/python-session.py model.onnx
"""

import sys
import bonnx

model_path = sys.argv[1] if len(sys.argv) > 1 else "model.onnx"
rt = bonnx.Runtime(options=bonnx.SessionOptions(execution_mode="parallel"))
print(f"bonnx ABI {hex(rt.version())} ({rt.op_count()} ops)")

with rt.open_session(model_path) as sess:
    print("producer:", sess.metadata["producer_name"])
    print("inputs:", sess.input_names, "outputs:", sess.output_names)
    feeds = {info["name"]: bonnx.Tensor.empty(info["dtype"], [d if d > 0 else 1 for d in info["shape"]]) for info in sess.inputs}
    out = sess.run(feeds)
    for name, tensor in out.items():
        print(name, tensor.dtype, tensor.shape)
