import type { ReactNode } from 'react';
import { cn } from '@/lib/cn';

const cardClass = 'bg-fd-card rounded-lg text-sm my-4 p-4 border';

const badgeClass = {
  func: 'text-xs font-medium border px-1.5 py-0.5 rounded-lg not-prose bg-fdpy-func/10 text-fdpy-func border-fdpy-func/50',
  export:
    'text-xs font-medium border px-1.5 py-0.5 rounded-lg not-prose bg-fdpy-module/10 text-fdpy-module border-fdpy-module/50',
  type: 'text-xs font-medium border px-1.5 py-0.5 rounded-lg not-prose bg-fdpy-attribute/10 text-fdpy-attribute border-fdpy-attribute/50',
  class:
    'text-xs font-medium border px-1.5 py-0.5 rounded-lg not-prose bg-fdpy-class/10 text-fdpy-class border-fdpy-class/50',
  param:
    'text-xs font-medium border px-1.5 py-0.5 rounded-lg not-prose bg-fd-primary/10 text-fd-primary border-fd-primary/10',
} as const;

export function ApiFunction(props: {
  name: string;
  badge?: keyof typeof badgeClass;
  label?: string;
  signature?: string;
  children?: ReactNode;
}) {
  const tone = props.badge ?? 'func';
  return (
    <figure className={cn(cardClass)}>
      <div className="flex gap-2 items-center font-mono flex-wrap mb-3">
        <code className={badgeClass[tone]}>{props.label ?? tone}</code>
        <span className="font-semibold text-fd-foreground">{props.name}</span>
        {props.signature && (
          <code className="not-prose text-xs text-fd-muted-foreground break-all">
            {props.signature}
          </code>
        )}
      </div>
      <div className="text-fd-muted-foreground prose-no-margin space-y-3">{props.children}</div>
    </figure>
  );
}

export function ApiParam(props: { name: string; type?: string; children?: ReactNode }) {
  return (
    <div
      data-parameter=""
      className="bg-fd-secondary text-sm p-3 border rounded-none first:rounded-t-lg last:rounded-b-lg -mt-px first:mt-0"
    >
      <div className="flex flex-wrap gap-2 items-center font-mono text-fd-foreground">
        <code className={badgeClass.param}>param</code>
        <span className="font-medium">{props.name}</span>
        {props.type && (
          <code className="ms-auto text-fd-muted-foreground not-prose text-xs break-all">
            {props.type}
          </code>
        )}
      </div>
      <div className="text-fd-muted-foreground prose-no-margin mt-1.5 empty:hidden">
        {props.children}
      </div>
    </div>
  );
}

export function ApiReturn(props: { type: string; children?: ReactNode }) {
  return (
    <div className="border bg-fd-secondary rounded-lg p-3 mt-2">
      <div className="flex flex-wrap gap-2 items-center not-prose">
        <p className="font-medium text-fd-foreground me-auto">Returns</p>
        <code className="font-mono text-xs text-fd-muted-foreground break-all">{props.type}</code>
      </div>
      <div className="text-fd-muted-foreground prose-no-margin mt-1 empty:hidden">
        {props.children}
      </div>
    </div>
  );
}
