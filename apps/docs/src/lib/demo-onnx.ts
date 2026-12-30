import { Tensor, type TensorDType, type TensorInfo } from '@ponraaj/bonnx-sdk/wasm';

export type DemoModelId = 'add' | 'reduce_mean' | 'relu';

export interface DemoModelSpec {
  readonly id: DemoModelId;
  readonly label: string;
  readonly description: string;
  readonly bytes: Uint8Array;
  readonly defaultFeeds: Record<string, { dtype: TensorDType; shape: number[]; data: number[] }>;
}

const enc = new TextEncoder();

function varint(n: number): Uint8Array {
  const out: number[] = [];
  let v = n >>> 0;
  while (true) {
    const b = v & 0x7f;
    v >>>= 7;
    if (v) out.push(b | 0x80);
    else {
      out.push(b);
      return new Uint8Array(out);
    }
  }
}

function cat(...parts: Uint8Array[]): Uint8Array {
  let total = 0;
  for (const p of parts) total += p.byteLength;
  const out = new Uint8Array(total);
  let off = 0;
  for (const p of parts) {
    out.set(p, off);
    off += p.byteLength;
  }
  return out;
}

const fV = (k: number, v: number) => cat(varint((k << 3) | 0), varint(v));
const fB = (k: number, v: Uint8Array) => cat(varint((k << 3) | 2), varint(v.byteLength), v);
const fS = (k: number, s: string) => fB(k, enc.encode(s));

const dimVal = (v: number) => fV(1, v);
const dimParam = (p: string) => fS(2, p);

function valueInfo(name: string, elemType: number, dims: Uint8Array[], doc?: string): Uint8Array {
  const shape = cat(...dims.map((d) => fB(1, d)));
  const tt = cat(fV(1, elemType), fB(2, shape));
  const tp = fB(1, tt);
  return doc ? cat(fS(1, name), fB(2, tp), fS(3, doc)) : cat(fS(1, name), fB(2, tp));
}

function wrapModel(
  graph: Uint8Array,
  doc: string,
  meta: Readonly<Record<string, string>>,
): Uint8Array {
  const props = Object.entries(meta).map(([k, v]) => fB(14, cat(fS(1, k), fS(2, v))));
  return cat(
    fV(1, 9),
    fS(2, 'bonnx-playground'),
    fS(3, '0.1.0'),
    fS(4, 'ai.onnx'),
    fV(5, 1),
    fS(6, doc),
    fB(7, graph),
    fB(8, cat(fS(1, ''), fV(2, 17))),
    ...props,
  );
}

export function buildDemoModels(): DemoModelSpec[] {
  const addNode = cat(fS(1, 'a'), fS(1, 'b'), fS(2, 'y'), fS(4, 'Add'));
  const addGraph = cat(
    fB(1, addNode),
    fS(2, 'add_demo'),
    fB(11, valueInfo('a', 1, [dimVal(1), dimVal(4)], 'First operand')),
    fB(11, valueInfo('b', 1, [dimVal(1), dimVal(4)], 'Second operand')),
    fB(12, valueInfo('y', 1, [dimVal(1), dimVal(4)], 'Element-wise sum')),
  );

  const rmNode = cat(
    fS(1, 'x'),
    fS(2, 'mean'),
    fS(4, 'ReduceMean'),
    fB(5, cat(fS(1, 'axes'), fV(20, 7), fV(8, 0))),
    fB(5, cat(fS(1, 'keepdims'), fV(20, 2), fV(3, 0))),
  );
  const rmGraph = cat(
    fB(1, rmNode),
    fS(2, 'reduce_mean_demo'),
    fB(11, valueInfo('x', 1, [dimVal(2), dimVal(3)], 'Input matrix [2, 3]')),
    fB(12, valueInfo('mean', 1, [dimVal(3)], 'Column averages [3]')),
  );

  const reluNode = cat(fS(1, 'x'), fS(2, 'y'), fS(4, 'Relu'));
  const reluGraph = cat(
    fB(1, reluNode),
    fS(2, 'relu_dynamic_demo'),
    fB(11, valueInfo('x', 1, [dimParam('batch'), dimVal(6)], 'Dynamic-batch activation input')),
    fB(12, valueInfo('y', 1, [dimParam('batch'), dimVal(6)], 'Rectified output')),
  );

  return [
    {
      id: 'add',
      label: 'Add [1, 4]',
      description: 'Element-wise f32 addition.',
      bytes: wrapModel(addGraph, 'Element-wise Add example', { op: 'Add', dtype: 'f32' }),
      defaultFeeds: {
        a: { dtype: 'f32', shape: [1, 4], data: [1, 2, 3, 4] },
        b: { dtype: 'f32', shape: [1, 4], data: [5, 6, 7, 8] },
      },
    },
    {
      id: 'reduce_mean',
      label: 'ReduceMean [2, 3]',
      description: 'Reduces axis 0 with keepdims=0.',
      bytes: wrapModel(rmGraph, 'ReduceMean along axis 0', { op: 'ReduceMean', axis: '0' }),
      defaultFeeds: {
        x: { dtype: 'f32', shape: [2, 3], data: [1, 2, 3, 5, 6, 7] },
      },
    },
    {
      id: 'relu',
      label: 'Relu [batch, 6]',
      description: 'Symbolic batch dimension with negative clamping.',
      bytes: wrapModel(reluGraph, 'Dynamic-batch Relu example', { op: 'Relu', symbolic: 'batch' }),
      defaultFeeds: {
        x: { dtype: 'f32', shape: [2, 6], data: [-3, -1, 0, 2, 4, -0.5, 1, -2, 3, -4, 5, 0.25] },
      },
    },
  ];
}

export function defaultFeedForInfo(info: TensorInfo): { dtype: TensorDType; shape: number[]; data: number[] } {
  const dtype: TensorDType = info.dtype === 'unknown' ? 'f32' : info.dtype;
  const shape = info.shape.map((d) => (d > 0 ? d : 1));
  const size = shape.reduce((a, b) => a * b, 1);
  const capped = Math.min(size, 64);
  const data = Array.from({ length: capped }, (_, i) => (dtype === 'i64' || dtype === 'i32' ? i : Number((i * 0.25).toFixed(2))));
  return { dtype, shape, data };
}

export function makeTensorFromSpec(spec: { dtype: TensorDType; shape: number[]; data: (number | string | boolean)[] }): Tensor {
  if (spec.data.length === 0) return Tensor.empty(spec.dtype, spec.shape);
  switch (spec.dtype) {
    case 'f32':
      return Tensor.f32(spec.data as number[], spec.shape);
    case 'f64':
      return Tensor.f64(spec.data as number[], spec.shape);
    case 'i64':
      return Tensor.i64(spec.data as number[], spec.shape);
    case 'i32':
      return Tensor.i32(spec.data as number[], spec.shape);
    case 'u8':
      return Tensor.u8(spec.data as number[], spec.shape);
    case 'i8':
      return Tensor.i8(spec.data as number[], spec.shape);
    case 'bool':
      return Tensor.bool(spec.data as boolean[], spec.shape);
    case 'string':
      return Tensor.string(spec.data as string[], spec.shape);
    default:
      return Tensor.empty(spec.dtype, spec.shape);
  }
}

export function formatShape(info: TensorInfo): string {
  if (info.unknownRank) return '[?]';
  const dims = info.shape.map((d, i) => {
    const param = info.dimParams?.[i];
    if (d < 0) return param && param.length > 0 ? param : '?';
    return String(d);
  });
  return `[${dims.join(', ')}]`;
}
