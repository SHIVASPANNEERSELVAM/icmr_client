export interface GraphStats {
  backend: string;
  neo4j_connected: boolean;
  total_nodes: number;
  total_relationships: number;
  node_counts_by_type: Record<string, number>;
  relationship_counts_by_type: Record<string, number>;
  processed_documents: number;
  failed_documents: number;
  total_manifest_documents: number;
  source_grounded_passages: number;
  required_node_threshold: number;
  threshold_achieved: boolean;
  node_shortfall: number;
  generated_at: string;
}

export interface SystemStats {
  graph: GraphStats;
  documents: {
    total: number;
    processed: number;
    downloaded: number;
    failed: number;
    duplicates: number;
  };
  vector_index: {
    ready: boolean;
    indexed_passages: number;
    embedding_backend: string;
  };
  llm: {
    connected: boolean;
    url: string;
    configured_model: string;
    model_available: boolean;
    available_models: string[];
  };
  last_ingestion_time: string;
  ingestion_running: boolean;
}

export interface DocumentRecord {
  doc_id: string;
  title: string;
  specialty: string;
  official_url: string;
  source_page_url: string;
  local_path: string;
  sha256: string;
  file_size_bytes: number;
  retrieval_date: string;
  version: string;
  page_count: number;
  status: string;
  is_scanned: boolean;
  ocr_applied: boolean;
  error_message?: string | null;
}

export interface RetrievedEvidence {
  passage_id: string;
  doc_id: string;
  doc_title: string;
  official_url: string;
  specialty: string;
  page_number: number;
  section_title: string;
  passage_text: string;
  hybrid_score: number;
  vector_score: number;
  graph_score: number;
  entity_score: number;
  title_boost: number;
  matched_entities: string[];
}

export interface ClinicalAnswerResponse {
  question: string;
  abstained: boolean;
  abstention_reason?: string | null;
  direct_answer: string;
  clinical_workflow: string;
  diagnostic_investigations: string;
  treatment_information: string;
  follow_up_information: string;
  source_guideline_title: string;
  original_source_url: string;
  page_number?: number | null;
  relevant_section: string;
  evidence_excerpts: RetrievedEvidence[];
  query_entities: { label: string; name: string; node_id: string }[];
  population_detected: string;
  llm_backend: string;
  disclaimer: string;
}

export interface GraphNode {
  node_id: string;
  name?: string;
  title?: string;
  canonical_name?: string;
  labels: string[];
  doc_id?: string;
  doc_title?: string;
  official_url?: string;
  page_number?: number;
  section_title?: string;
  passage_text?: string;
  description?: string;
  specialty?: string;
}

export interface GraphEdge {
  source: string;
  target: string;
  type: string;
}

export interface EvaluationResults {
  status?: string;
  message?: string;
  evaluated_at?: string;
  total_questions?: number;
  answerable_questions?: number;
  abstention_test_questions?: number;
  precision_at_5?: number;
  recall_at_5?: number;
  hit_at_5?: number;
  mrr?: number;
  citation_coverage?: number;
  correct_document_retrieval_top1?: number;
  unsupported_claim_rate?: number;
  abstention_rate?: number;
  abstention_correctness?: number;
  retrieval_failures?: Array<{
    id: string;
    question: string;
    category?: string;
    reason?: string;
    retrieved_titles?: string[];
  }>;
}
