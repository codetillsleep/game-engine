import type * as THREE from "three";
import type { AnnotationDocument } from "@/lib/annotations";
import { cloneThreeObject, type NativeFaceCounts } from "@/lib/viewport";

export interface ActiveModelRecord {
  filename: string;
  format: string;
  fileSizeBytes: number | null;
  buffer: ArrayBuffer;
  nativeFaceCounts?: NativeFaceCounts;
  cachedObject?: THREE.Object3D;
  isRepaired?: boolean;
  updatedAt: number;
}

const DB_NAME = "ai3d_platform_cache";
const STORE_NAME = "active_model";
const MODEL_KEY = "current";

let memoryModel: ActiveModelRecord | null = null;
let memoryAnnotationDoc: AnnotationDocument | null = null;

function disposeCachedObject(obj: THREE.Object3D | undefined): void {
  if (!obj) return;
  obj.traverse((child) => {
    if ("geometry" in child && child.geometry && typeof child.geometry === "object") {
      const geom = child.geometry as { dispose?: () => void };
      geom.dispose?.();
    }
    if ("material" in child && child.material) {
      const mats = Array.isArray(child.material) ? child.material : [child.material];
      for (const mat of mats) {
        if (mat && typeof mat === "object" && "dispose" in mat) {
          (mat as { dispose?: () => void }).dispose?.();
        }
      }
    }
  });
}

function openModelDb(): Promise<IDBDatabase | null> {
  if (typeof indexedDB === "undefined") {
    return Promise.resolve(null);
  }
  return new Promise((resolve) => {
    try {
      const req = indexedDB.open(DB_NAME, 1);
      req.onupgradeneeded = () => {
        const db = req.result;
        if (!db.objectStoreNames.contains(STORE_NAME)) {
          db.createObjectStore(STORE_NAME);
        }
      };
      req.onsuccess = () => resolve(req.result);
      req.onerror = () => resolve(null);
    } catch {
      resolve(null);
    }
  });
}

async function persistModelToIdb(record: Omit<ActiveModelRecord, "cachedObject">): Promise<void> {
  const db = await openModelDb();
  if (!db) return;
  await new Promise<void>((resolve) => {
    try {
      const tx = db.transaction(STORE_NAME, "readwrite");
      tx.objectStore(STORE_NAME).put(record, MODEL_KEY);
      tx.oncomplete = () => {
        db.close();
        resolve();
      };
      tx.onerror = () => {
        db.close();
        resolve();
      };
    } catch {
      db.close();
      resolve();
    }
  });
}

async function readModelFromIdb(): Promise<ActiveModelRecord | null> {
  const db = await openModelDb();
  if (!db) return null;
  return new Promise((resolve) => {
    try {
      const tx = db.transaction(STORE_NAME, "readonly");
      const req = tx.objectStore(STORE_NAME).get(MODEL_KEY);
      req.onsuccess = () => {
        const val = req.result as ActiveModelRecord | undefined;
        db.close();
        resolve(val && val.buffer instanceof ArrayBuffer ? val : null);
      };
      req.onerror = () => {
        db.close();
        resolve(null);
      };
    } catch {
      db.close();
      resolve(null);
    }
  });
}

async function clearModelInIdb(): Promise<void> {
  const db = await openModelDb();
  if (!db) return;
  await new Promise<void>((resolve) => {
    try {
      const tx = db.transaction(STORE_NAME, "readwrite");
      tx.objectStore(STORE_NAME).delete(MODEL_KEY);
      tx.oncomplete = () => {
        db.close();
        resolve();
      };
      tx.onerror = () => {
        db.close();
        resolve();
      };
    } catch {
      db.close();
      resolve();
    }
  });
}

export function setActiveModel(record: ActiveModelRecord): void {
  if (memoryModel?.cachedObject && memoryModel.cachedObject !== record.cachedObject) {
    disposeCachedObject(memoryModel.cachedObject);
  }
  const cloned = record.cachedObject ? cloneThreeObject(record.cachedObject) : undefined;
  const copyBuf = record.buffer.slice(0);
  memoryModel = {
    filename: record.filename,
    format: record.format,
    fileSizeBytes: record.fileSizeBytes,
    buffer: copyBuf,
    nativeFaceCounts: record.nativeFaceCounts,
    cachedObject: cloned,
    isRepaired: Boolean(record.isRepaired),
    updatedAt: record.updatedAt,
  };
  void persistModelToIdb({
    filename: record.filename,
    format: record.format,
    fileSizeBytes: record.fileSizeBytes,
    buffer: copyBuf,
    nativeFaceCounts: record.nativeFaceCounts,
    isRepaired: Boolean(record.isRepaired),
    updatedAt: record.updatedAt,
  });
}

export function updateActiveModelObject(
  obj: THREE.Object3D,
  filename: string,
  isRepaired: boolean,
): void {
  if (!memoryModel) return;
  disposeCachedObject(memoryModel.cachedObject);
  memoryModel = {
    ...memoryModel,
    filename,
    isRepaired,
    cachedObject: cloneThreeObject(obj),
    updatedAt: Date.now(),
  };
}

export function getActiveModelSync(): ActiveModelRecord | null {
  if (!memoryModel) return null;
  return {
    ...memoryModel,
    cachedObject: memoryModel.cachedObject ? cloneThreeObject(memoryModel.cachedObject) : undefined,
  };
}

export async function loadActiveModelAsync(): Promise<ActiveModelRecord | null> {
  const inMemory = getActiveModelSync();
  if (inMemory) {
    return inMemory;
  }
  const fromIdb = await readModelFromIdb();
  if (!fromIdb) {
    return null;
  }
  memoryModel = fromIdb;
  return fromIdb;
}

export function clearActiveModel(): void {
  disposeCachedObject(memoryModel?.cachedObject);
  memoryModel = null;
  memoryAnnotationDoc = null;
  void clearModelInIdb();
}

export function setActiveAnnotationDoc(doc: AnnotationDocument | null): void {
  memoryAnnotationDoc = doc;
}

export function getActiveAnnotationDoc(): AnnotationDocument | null {
  return memoryAnnotationDoc;
}
