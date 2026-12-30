import { resolve } from 'node:path';
import { defineConfig } from 'fumadocs-mdx/config';
import {
  createFileSystemGeneratorCache,
  createGenerator,
  remarkAutoTypeTable,
} from 'fumadocs-typescript';

const generator = createGenerator({
  cache: createFileSystemGeneratorCache('.cache/fumadocs-typescript'),
  tsconfigPath: resolve(process.cwd(), '../../sdk/ts/tsconfig.json'),
});

export default defineConfig({
  mdxOptions: {
    remarkPlugins: (v) => [[remarkAutoTypeTable, { generator }], ...v],
  },
});
