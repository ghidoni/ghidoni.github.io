import type { APIContext } from 'astro';
import { buildFeed } from '../../lib/feed';

export async function GET(context: APIContext) {
  return buildFeed('pt-br', context.site);
}
