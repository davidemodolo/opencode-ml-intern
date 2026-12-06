import { readFile } from "node:fs/promises"
import { join } from "node:path"

interface BackendEntry {
  readonly gpus?: number
  readonly usd_per_hour?: Readonly<Record<string, number>>
  readonly max_runs?: number
}

/** GPU counts, hourly prices and runs per job the MCP server saves in catalog.json each time it lists the hardware. */
export class Catalog {
  constructor(private readonly backends: Readonly<Record<string, BackendEntry>> = {}) {}

  static async read(dataDir: string): Promise<Catalog> {
    try {
      const data = JSON.parse(await readFile(join(dataDir, "catalog.json"), "utf8")) as { backends?: Record<string, BackendEntry> }
      return new Catalog(data.backends ?? {})
    } catch {
      return new Catalog()
    }
  }

  get localGpus(): number {
    return this.backends.local?.gpus ?? 0
  }

  /** How many times a job may run on the backend, counting relaunches after a failure. */
  maxRuns(backend: string): number {
    const runs = this.backends[backend]?.max_runs
    return typeof runs === "number" && Number.isInteger(runs) && runs >= 1 ? runs : 1
  }

  usdPerHour(backend: string, hardware: string | undefined): number | undefined {
    if (hardware === undefined) return undefined
    const price = this.backends[backend]?.usd_per_hour?.[hardware]
    return typeof price === "number" ? price : undefined
  }
}
