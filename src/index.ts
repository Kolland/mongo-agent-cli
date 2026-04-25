import { Server } from '@modelcontextprotocol/sdk/server/index.js';
import { StdioServerTransport } from '@modelcontextprotocol/sdk/server/stdio.js';
import { CallToolRequestSchema, ListToolsRequestSchema } from '@modelcontextprotocol/sdk/types.js';
import { MongoClient, Document } from 'mongodb';
import * as dotenv from 'dotenv';

dotenv.config();

// ---------------------------------------------------------------------------
// Config
// ---------------------------------------------------------------------------

const MAX_RESULTS = parseInt(process.env.MAX_RESULTS ?? '50');
const QUERY_TIMEOUT_MS = parseInt(process.env.QUERY_TIMEOUT_MS ?? '5000');
const SCHEMA_SAMPLE_SIZE = 20;

interface ClusterConfig {
  uri: string;
  db: string;
  collections: string[];
  maskedFields: string[];
}

function loadConfig(): Record<string, ClusterConfig> {
  const names = (process.env.CLUSTERS ?? '').split(',').map(s => s.trim()).filter(Boolean);
  if (names.length === 0) {
    throw new Error('CLUSTERS env var is required (comma-separated cluster names)');
  }

  const config: Record<string, ClusterConfig> = {};
  for (const name of names) {
    const uri = process.env[`CLUSTER_${name}_URI`];
    const db = process.env[`CLUSTER_${name}_DB`];
    const collections = process.env[`CLUSTER_${name}_COLLECTIONS`];
    if (!uri || !db || !collections) {
      throw new Error(`Missing config for cluster "${name}": need CLUSTER_${name}_URI, CLUSTER_${name}_DB, CLUSTER_${name}_COLLECTIONS`);
    }
    config[name] = {
      uri,
      db,
      collections: collections.split(',').map(s => s.trim()).filter(Boolean),
      maskedFields: (process.env[`CLUSTER_${name}_MASKED_FIELDS`] ?? '').split(',').map(s => s.trim()).filter(Boolean),
    };
  }
  return config;
}

const CLUSTERS = loadConfig();

// ---------------------------------------------------------------------------
// MongoDB connections (lazy, one client per cluster)
// ---------------------------------------------------------------------------

const clients: Record<string, MongoClient> = {};

async function getDb(cluster: string) {
  if (!clients[cluster]) {
    clients[cluster] = new MongoClient(CLUSTERS[cluster].uri, {
      readPreference: 'secondaryPreferred',
    });
    await clients[cluster].connect();
  }
  return clients[cluster].db(CLUSTERS[cluster].db);
}

// ---------------------------------------------------------------------------
// Security helpers
// ---------------------------------------------------------------------------

const BLOCKED_OPERATORS = new Set(['$where', '$function', '$accumulator']);
const BLOCKED_STAGES = new Set(['$out', '$merge']);

function validateCluster(cluster: string): ClusterConfig {
  const config = CLUSTERS[cluster];
  if (!config) {
    throw new Error(`Unknown cluster "${cluster}". Available: ${Object.keys(CLUSTERS).join(', ')}`);
  }
  return config;
}

function validateCollection(config: ClusterConfig, collection: string): void {
  if (!config.collections.includes(collection)) {
    throw new Error(`Collection "${collection}" is not allowed. Allowed: ${config.collections.join(', ')}`);
  }
}

function blockDangerousOperators(obj: unknown): void {
  if (typeof obj !== 'object' || obj === null) return;
  for (const [key, value] of Object.entries(obj as Record<string, unknown>)) {
    if (BLOCKED_OPERATORS.has(key)) {
      throw new Error(`Operator "${key}" is not allowed for security reasons`);
    }
    blockDangerousOperators(value);
  }
}

function maskFields(docs: Document[], maskedFields: string[]): Document[] {
  if (maskedFields.length === 0) return docs;
  return docs.map(doc => {
    const masked = { ...doc };
    for (const field of maskedFields) {
      if (field in masked) masked[field] = '***MASKED***';
    }
    return masked;
  });
}

function auditLog(cluster: string, tool: string, params: unknown, resultCount: number): void {
  process.stderr.write(
    `[AUDIT] ${JSON.stringify({ ts: new Date().toISOString(), cluster, tool, params, resultCount })}\n`
  );
}

// ---------------------------------------------------------------------------
// Schema inference
// ---------------------------------------------------------------------------

function inferSchema(docs: Document[]): Record<string, string> {
  const schema: Record<string, Set<string>> = {};

  function inferType(value: unknown): string {
    if (value === null) return 'null';
    if (Array.isArray(value)) return 'array';
    if (value instanceof Date) return 'date';
    if (typeof value === 'object' && '_bsontype' in (value as object)) return (value as { _bsontype: string })._bsontype;
    return typeof value;
  }

  for (const doc of docs) {
    for (const [key, value] of Object.entries(doc)) {
      if (!schema[key]) schema[key] = new Set();
      schema[key].add(inferType(value));
    }
  }

  return Object.fromEntries(
    Object.entries(schema).map(([k, types]) => [k, [...types].join(' | ')])
  );
}

// ---------------------------------------------------------------------------
// MCP server
// ---------------------------------------------------------------------------

const server = new Server(
  { name: 'db-mcp-server', version: '1.0.0' },
  { capabilities: { tools: {} } }
);

server.setRequestHandler(ListToolsRequestSchema, async () => ({
  tools: [
    {
      name: 'db_list_clusters',
      description: 'List all configured clusters and their allowed collections',
      inputSchema: { type: 'object', properties: {}, required: [] },
    },
    {
      name: 'db_find',
      description: 'Find documents in a collection',
      inputSchema: {
        type: 'object',
        properties: {
          cluster: { type: 'string', description: 'Cluster name' },
          collection: { type: 'string', description: 'Collection name' },
          filter: { type: 'object', description: 'MongoDB filter (default: {})' },
          projection: { type: 'object', description: 'Fields to include/exclude' },
          sort: { type: 'object', description: 'Sort order' },
          limit: { type: 'number', description: `Max docs to return (max ${MAX_RESULTS})` },
          skip: { type: 'number', description: 'Docs to skip' },
        },
        required: ['cluster', 'collection'],
      },
    },
    {
      name: 'db_count',
      description: 'Count documents matching a filter',
      inputSchema: {
        type: 'object',
        properties: {
          cluster: { type: 'string' },
          collection: { type: 'string' },
          filter: { type: 'object', description: 'MongoDB filter (default: {})' },
        },
        required: ['cluster', 'collection'],
      },
    },
    {
      name: 'db_aggregate',
      description: 'Run an aggregation pipeline on a collection. $out and $merge stages are blocked.',
      inputSchema: {
        type: 'object',
        properties: {
          cluster: { type: 'string' },
          collection: { type: 'string' },
          pipeline: { type: 'array', description: 'Array of aggregation stage objects' },
        },
        required: ['cluster', 'collection', 'pipeline'],
      },
    },
    {
      name: 'db_get_schema',
      description: 'Fetch the most recent documents from a collection and infer field shapes/types. Use this to understand the data model before querying.',
      inputSchema: {
        type: 'object',
        properties: {
          cluster: { type: 'string' },
          collection: { type: 'string' },
          sampleSize: { type: 'number', description: `Number of recent docs to sample (default: ${SCHEMA_SAMPLE_SIZE})` },
        },
        required: ['cluster', 'collection'],
      },
    },
  ],
}));

server.setRequestHandler(CallToolRequestSchema, async (request) => {
  const { name, arguments: args = {} } = request.params;

  try {
    // db_list_clusters
    if (name === 'db_list_clusters') {
      const result = Object.entries(CLUSTERS).map(([cluster, config]) => ({
        cluster,
        db: config.db,
        collections: config.collections,
      }));
      auditLog('*', 'db_list_clusters', {}, result.length);
      return { content: [{ type: 'text', text: JSON.stringify(result, null, 2) }] };
    }

    const { cluster, collection } = args as { cluster: string; collection: string };
    const config = validateCluster(cluster);
    validateCollection(config, collection);
    const db = await getDb(cluster);

    // db_find
    if (name === 'db_find') {
      const { filter = {}, projection, sort, limit, skip } = args as {
        filter?: Document; projection?: Document; sort?: Document; limit?: number; skip?: number;
      };
      blockDangerousOperators(filter);

      const effectiveLimit = Math.min(limit ?? MAX_RESULTS, MAX_RESULTS);
      let cursor = db.collection(collection).find(filter).maxTimeMS(QUERY_TIMEOUT_MS);
      if (projection) cursor = cursor.project(projection);
      if (sort) cursor = cursor.sort(sort);
      if (skip) cursor = cursor.skip(skip);
      cursor = cursor.limit(effectiveLimit);

      const docs = await cursor.toArray();
      const result = maskFields(docs, config.maskedFields);
      auditLog(cluster, 'db_find', { collection, filter, limit: effectiveLimit }, result.length);
      return { content: [{ type: 'text', text: JSON.stringify(result, null, 2) }] };
    }

    // db_count
    if (name === 'db_count') {
      const { filter = {} } = args as { filter?: Document };
      blockDangerousOperators(filter);

      const count = await db.collection(collection)
        .countDocuments(filter, { maxTimeMS: QUERY_TIMEOUT_MS });
      auditLog(cluster, 'db_count', { collection, filter }, 1);
      return { content: [{ type: 'text', text: JSON.stringify({ count }) }] };
    }

    // db_aggregate
    if (name === 'db_aggregate') {
      const { pipeline } = args as { pipeline: Document[] };

      for (const stage of pipeline) {
        const stageKey = Object.keys(stage)[0];
        if (BLOCKED_STAGES.has(stageKey)) {
          throw new Error(`Aggregation stage "${stageKey}" is not allowed`);
        }
        blockDangerousOperators(stage);
      }

      // Enforce result cap if no $limit stage present
      if (!pipeline.some(s => '$limit' in s)) {
        pipeline.push({ $limit: MAX_RESULTS });
      }

      const docs = await db.collection(collection)
        .aggregate(pipeline, { maxTimeMS: QUERY_TIMEOUT_MS })
        .toArray();
      const result = maskFields(docs, config.maskedFields);
      auditLog(cluster, 'db_aggregate', { collection, stages: pipeline.map(s => Object.keys(s)[0]) }, result.length);
      return { content: [{ type: 'text', text: JSON.stringify(result, null, 2) }] };
    }

    // db_get_schema
    if (name === 'db_get_schema') {
      const { sampleSize = SCHEMA_SAMPLE_SIZE } = args as { sampleSize?: number };

      const docs = await db.collection(collection)
        .find({})
        .sort({ _id: -1 })
        .limit(sampleSize)
        .maxTimeMS(QUERY_TIMEOUT_MS)
        .toArray();

      const schema = inferSchema(docs);
      const result = {
        cluster,
        collection,
        sampledDocs: docs.length,
        fields: schema,
      };
      auditLog(cluster, 'db_get_schema', { collection, sampleSize }, docs.length);
      return { content: [{ type: 'text', text: JSON.stringify(result, null, 2) }] };
    }

    throw new Error(`Unknown tool: ${name}`);
  } catch (err) {
    const message = err instanceof Error ? err.message : String(err);
    return { content: [{ type: 'text', text: `Error: ${message}` }], isError: true };
  }
});

// ---------------------------------------------------------------------------
// Start
// ---------------------------------------------------------------------------

async function main() {
  const transport = new StdioServerTransport();
  await server.connect(transport);
  const clusterNames = Object.keys(CLUSTERS).join(', ');
  process.stderr.write(`[db-mcp-server] Running — clusters: ${clusterNames}\n`);
}

main().catch(err => {
  process.stderr.write(`[db-mcp-server] Fatal: ${err.message}\n`);
  process.exit(1);
});
