import type { ReactNode } from 'react';
import { PySourceCode } from 'fumadocs-python/components';
import { cn } from '@/lib/cn';

const cardClass = 'bg-fd-card rounded-lg text-sm my-6 p-3 border';

const badgeClass = {
  func: 'text-xs font-medium border px-1.5 py-0.5 rounded-lg not-prose bg-fdpy-func/10 text-fdpy-func border-fdpy-func/50',
  attribute:
    'text-xs font-medium border px-1.5 py-0.5 rounded-lg not-prose bg-fdpy-attribute/10 text-fdpy-attribute border-fdpy-attribute/50',
  class:
    'text-xs font-medium border px-1.5 py-0.5 rounded-lg not-prose bg-fdpy-class/10 text-fdpy-class border-fdpy-class/50',
  module:
    'text-xs font-medium border px-1.5 py-0.5 rounded-lg not-prose bg-fdpy-module/10 text-fdpy-module border-fdpy-module/50',
  primary:
    'text-xs font-medium border px-1.5 py-0.5 rounded-lg not-prose bg-fd-primary/10 text-fd-primary border-fd-primary/10',
} as const;

export function PyFunction(props: {
  name: string;
  type: string;
  kind?: 'func' | 'constructor';
  children?: ReactNode;
}) {
  return (
    <figure className={cn(cardClass)}>
      <div className="flex gap-2 items-center font-mono flex-wrap mb-4">
        <code className={badgeClass.func}>{props.kind ?? 'func'}</code>
        <span className="font-semibold text-fd-foreground">{props.name}</span>
        <code className="not-prose text-xs text-fd-muted-foreground break-all">{props.type}</code>
      </div>
      <div className="text-fd-muted-foreground prose-no-margin">{props.children}</div>
    </figure>
  );
}

export function PyAttribute(props: {
  name: string;
  type?: string;
  value?: string;
  children?: ReactNode;
}) {
  return (
    <div className="p-3">
      <div className="flex gap-2 items-center flex-wrap font-mono">
        <code className={badgeClass.attribute}>attribute</code>
        <span className="font-medium text-fd-foreground">{props.name}</span>
        {props.type && (
          <code className="not-prose text-fd-muted-foreground text-xs break-all">{props.type}</code>
        )}
      </div>
      <div className="text-fd-muted-foreground prose-no-margin mt-2 empty:hidden space-y-1.5">
        {props.value && <code className="not-prose text-xs block break-all">= {props.value}</code>}
        {props.children}
      </div>
    </div>
  );
}

export function PyAttributes({ children }: { children?: ReactNode }) {
  return <figure className={cn(cardClass, 'p-0 divide-y')}>{children}</figure>;
}

export function PyParameter(props: {
  name: string;
  type?: string;
  value?: string;
  children?: ReactNode;
}) {
  return (
    <div
      data-parameter=""
      className="bg-fd-secondary text-sm p-3 border rounded-none first:rounded-t-lg last:rounded-b-lg -mt-px first:mt-0"
    >
      <div className="flex flex-wrap gap-2 items-center font-mono text-fd-foreground">
        <code className={badgeClass.primary}>param</code>
        <span className="font-medium">{props.name}</span>
        {props.type && (
          <code className="ms-auto text-fd-muted-foreground not-prose text-xs break-all">
            {props.type}
          </code>
        )}
      </div>
      <div className="text-fd-muted-foreground prose-no-margin mt-2 empty:hidden space-y-1">
        {props.value && (
          <code className="not-prose text-xs block break-all">default: {props.value}</code>
        )}
        {props.children}
      </div>
    </div>
  );
}

export function PyFunctionReturn({ type, children }: { type?: string; children?: ReactNode }) {
  return (
    <div className="border bg-fd-secondary rounded-lg p-3 mt-2">
      <div className="flex flex-wrap gap-2 items-center not-prose">
        <p className="font-medium text-fd-foreground me-auto">Returns</p>
        <code className="font-mono text-xs text-fd-muted-foreground break-all">
          {type ?? 'None'}
        </code>
      </div>
      <div className="text-fd-muted-foreground prose-no-margin mt-1 empty:hidden">{children}</div>
    </div>
  );
}

export { PySourceCode };
