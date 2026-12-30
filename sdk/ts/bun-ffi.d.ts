declare module "bun:ffi" {
  export type FFIPointer = number & { readonly __bunFfiPointer: unique symbol };

  export const FFIType: {
    readonly ptr: "ptr";
    readonly u32: "u32";
    readonly i32: "i32";
    readonly u64: "u64";
    readonly i64: "i64";
  };

  export interface FFIFunctionDef {
    readonly args: readonly ("ptr" | "u32" | "i32" | "u64" | "i64")[];
    readonly returns: "ptr" | "u32" | "i32" | "u64" | "i64";
  }

  export function ptr(value: ArrayBufferView): FFIPointer;
  export function dlopen<T extends Record<string, FFIFunctionDef>>(
    path: string,
    symbols: T,
  ): { readonly symbols: Record<keyof T, (...args: never[]) => number | bigint> };
}
