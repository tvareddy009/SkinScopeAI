##!/usr/bin/env python3
"""
Build Index Script

Builds/rebuilds hybrid search indices (BM25 + semantic).
If the real RetrievalService is missing, we fall back to a dummy
service that writes a corpus to disk (no FAISS/BM25 yet).
"""

import os
import sys
import logging
import json
import time
from pathlib import Path
from types import SimpleNamespace

# Add the parent directory to sys.path to import services
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from services.config import Config
from services.pdf_service import PDFService  # must exist (wrapper class or real)

# --- Minimal fallback so the script can run without RetrievalService class ---
class DummyRetrievalService:
    """
    Fallback retrieval “service” that just writes the processed corpus to disk.
    It stubs the API used by IndexBuilder: .bm25_index/.dense_index, add_documents,
    save_indices, get_index_stats.
    """
    def __init__(self, out_dir: str = "faiss_index"):
        import os, time, json
        self._os = os
        self._time = time
        self._json = json
        self.out_dir = out_dir
        os.makedirs(self.out_dir, exist_ok=True)
        # provide clear() no-ops so build_index.py can call .clear()
        self.bm25_index = SimpleNamespace(clear=lambda: None)
        self.dense_index = SimpleNamespace(clear=lambda: None)
        self._docs = []

    def add_documents(self, documents: list[dict]) -> bool:
        self._docs = documents or []
        return True

    def save_indices(self) -> bool:
        # Write corpus to JSONL and a tiny meta file
        corpus_path = self._os.path.join(self.out_dir, "corpus.jsonl")
        meta_path = self._os.path.join(self.out_dir, "meta.json")
        with open(corpus_path, "w", encoding="utf-8") as f:
            for d in self._docs:
                f.write(self._json.dumps(d, ensure_ascii=False) + "\n")
        with open(meta_path, "w", encoding="utf-8") as f:
            self._json.dump(
                {
                    "count": len(self._docs),
                    "built_at": self._time.time(),
                    "note": "Dummy index (no BM25/FAISS yet)"
                },
                f, indent=2
            )
        return True

    def get_index_stats(self) -> dict:
        n = len(self._docs)
        return {
            "bm25_doc_count": n,
            "dense_doc_count": n,
            "total_documents": n,
        }
# ---------------------------------------------------------------------------

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

class IndexBuilder:
    """
    Builds search indices from research papers and documents.
    """

    def __init__(self):
        self.config = Config()
        self.pdf_service = PDFService()
        # 🔧 use dummy service until a real RetrievalService exists
        self.retrieval_service = DummyRetrievalService(
            self.config.get('FAISS_INDEX_FOLDER', 'faiss_index')
        )

        # Folders
        self.research_folder = self.config.get('RESEARCH_PAPERS_FOLDER', 'research_papers')
        self.faiss_folder = self.config.get('FAISS_INDEX_FOLDER', 'faiss_index')

        # Ensure folders exist
        os.makedirs(self.research_folder, exist_ok=True)
        os.makedirs(self.faiss_folder, exist_ok=True)

        # Statistics
        self.stats = {
            'pdfs_processed': 0,
            'pdfs_failed': 0,
            'documents_created': 0,
            'total_chunks': 0,
            'processing_time': 0
        }

    def process_research_papers(self):
        """Process all PDF files in the research papers folder."""
        logger.info(f"Scanning for PDF files in: {self.research_folder}")

        pdf_files = []
        for root, dirs, files in os.walk(self.research_folder):
            for file in files:
                if file.lower().endswith('.pdf'):
                    pdf_files.append(os.path.join(root, file))

        if not pdf_files:
            logger.warning(f"No PDF files found in {self.research_folder}")
            return []

        logger.info(f"Found {len(pdf_files)} PDF files to process")

        documents = []

        for pdf_path in pdf_files:
            try:
                logger.info(f"Processing: {os.path.basename(pdf_path)}")

                # Extract text and metadata
                text = self.pdf_service.extract_text(pdf_path)
                metadata = self.pdf_service.extract_metadata(pdf_path)

                if not text or len(text.strip()) < 100:
                    logger.warning(f"Insufficient text extracted from {pdf_path}")
                    self.stats['pdfs_failed'] += 1
                    continue

                # Create document chunks
                doc_chunks = self.create_document_chunks(pdf_path, text, metadata)

                documents.extend(doc_chunks)
                self.stats['pdfs_processed'] += 1
                self.stats['documents_created'] += len(doc_chunks)

                logger.info(f"Created {len(doc_chunks)} chunks from {os.path.basename(pdf_path)}")

            except Exception as e:
                logger.error(f"Failed to process {pdf_path}: {str(e)}")
                self.stats['pdfs_failed'] += 1
                continue

        logger.info(
            f"Processed {self.stats['pdfs_processed']} PDFs, "
            f"created {self.stats['documents_created']} document chunks"
        )

        return documents

    def create_document_chunks(self, pdf_path, text, metadata, chunk_size=1000, overlap=100):
        """Create searchable document chunks from PDF text."""
        filename = os.path.basename(pdf_path)
        title = metadata.get('title', filename)
        author = metadata.get('author', '')

        chunks = self.pdf_service.chunk_text(text, chunk_size, overlap)

        documents = []
        for i, chunk in enumerate(chunks):
            doc_id = f"{filename}_{i}"
            document = {
                'id': doc_id,
                'title': f"{title} (Part {i+1})",
                'content': chunk['text'],
                'metadata': {
                    'source_file': pdf_path,
                    'source_title': title,
                    'author': author,
                    'chunk_id': i,
                    'chunk_start': chunk['start'],
                    'chunk_end': chunk['end'],
                    'total_chunks': len(chunks),
                    'file_size': metadata.get('file_size', 0),
                    'page_count': metadata.get('page_count', 0),
                    'processed_date': time.time()
                }
            }
            documents.append(document)

        self.stats['total_chunks'] += len(chunks)
        return documents

    def add_sample_documents(self):
        """Add some sample ingredient-related documents for testing."""
        sample_docs = [
            {
                'id': 'sample_retinol_safety',
                'title': 'Retinol Safety in Cosmetic Applications',
                'content': '''
Retinol, a form of vitamin A, is widely used in anti-aging skincare products.
Clinical studies show retinol reduces fine lines and improves texture.
However, retinoids can cause irritation and photosensitivity; start low and wear sunscreen.
Pregnant and nursing women should avoid retinoid products due to potential teratogenic effects.
''',
                'metadata': {'source_type': 'sample', 'topic': 'retinol_safety', 'ingredient_class': 'anti_aging'}
            },
            {
                'id': 'sample_fragrance_allergens',
                'title': 'Common Fragrance Allergens in Cosmetics',
                'content': '''
Fragrances are common causes of allergic contact dermatitis.
EU requires disclosure of 26 specific fragrance allergens over thresholds.
Common allergens: linalool, limonene, citronellol, geraniol.
Patch testing is recommended; fragrance-free products for sensitive skin.
''',
                'metadata': {'source_type': 'sample', 'topic': 'fragrance_allergens', 'ingredient_class': 'fragrance'}
            },
            {
                'id': 'sample_aha_safety',
                'title': 'Alpha Hydroxy Acids: Benefits and Safety',
                'content': '''
AHAs (glycolic, lactic) exfoliate by loosening corneocyte bonds.
Benefits: smoother texture, less hyperpigmentation, fewer fine lines.
Risks: irritation and increased photosensitivity; use sun protection.
''',
                'metadata': {'source_type': 'sample', 'topic': 'aha_safety', 'ingredient_class': 'exfoliant'}
            },
            {
                'id': 'sample_niacinamide_benefits',
                'title': 'Niacinamide in Dermatology',
                'content': '''
Niacinamide (vitamin B3) helps acne, rosacea, hyperpigmentation.
Regulates sebum and reduces redness; generally well tolerated at 2–5%.
''',
                'metadata': {'source_type': 'sample', 'topic': 'niacinamide_benefits', 'ingredient_class': 'anti_aging'}
            },
            {
                'id': 'sample_sulfate_irritation',
                'title': 'Sulfates and Irritation Potential',
                'content': '''
SLS and SLES cleanse effectively but can irritate, especially SLS.
Barrier disruption and dryness can occur with prolonged exposure.
Alternatives: coco-/decyl-glucoside, sodium cocoyl isethionate.
''',
                'metadata': {'source_type': 'sample', 'topic': 'sulfate_irritation', 'ingredient_class': 'surfactant'}
            },
            {
                'id': 'sample_hyaluronic_acid',
                'title': 'Hyaluronic Acid: MW and Penetration',
                'content': '''
HA is a humectant; different molecular weights give surface vs. deeper hydration.
Sodium hyaluronate is common and stable; generally well tolerated at 0.1–2%.
''',
                'metadata': {'source_type': 'sample', 'topic': 'hyaluronic_acid', 'ingredient_class': 'humectant'}
            }
        ]
        logger.info(f"Adding {len(sample_docs)} sample documents")
        return sample_docs

    def build_indices(self, documents):
        """Build both BM25 and dense indices from documents (or dummy save)."""
        if not documents:
            logger.error("No documents available for indexing")
            return False

        logger.info(f"Building indices from {len(documents)} documents")
        try:
            # Clear existing indices (no-op for dummy)
            logger.info("Clearing existing indices...")
            if hasattr(self.retrieval_service.bm25_index, "clear"):
                self.retrieval_service.bm25_index.clear()
            if hasattr(self.retrieval_service.dense_index, "clear"):
                self.retrieval_service.dense_index.clear()

            # Add documents
            logger.info("Adding documents to indices...")
            success = self.retrieval_service.add_documents(documents)
            if not success:
                logger.error("Failed to add documents to indices")
                return False

            # Save/persist
            logger.info("Saving indices to disk...")
            save_success = self.retrieval_service.save_indices()
            if not save_success:
                logger.error("Failed to save indices")
                return False

            # Stats
            stats = self.retrieval_service.get_index_stats()
            logger.info("Index build completed successfully!")
            logger.info(f"BM25 documents: {stats['bm25_doc_count']}")
            logger.info(f"Dense documents: {stats['dense_doc_count']}")
            logger.info(f"Total unique documents: {stats['total_documents']}")
            return True

        except Exception as e:
            logger.error(f"Index building failed: {str(e)}")
            return False

    def save_processing_stats(self):
        """Save processing statistics to file."""
        stats_file = os.path.join(self.faiss_folder, 'build_stats.json')
        try:
            with open(stats_file, 'w') as f:
                json.dump(self.stats, f, indent=2)
            logger.info(f"Processing statistics saved to {stats_file}")
        except Exception as e:
            logger.warning(f"Failed to save statistics: {str(e)}")

    def print_summary(self):
        """Print build summary."""
        print("\n" + "="*60)
        print("INDEX BUILD SUMMARY")
        print("="*60)
        print(f"PDFs processed successfully: {self.stats['pdfs_processed']}")
        print(f"PDFs failed: {self.stats['pdfs_failed']}")
        print(f"Document chunks created: {self.stats['documents_created']}")
        print(f"Total processing time: {self.stats['processing_time']:.2f} seconds")
        if self.stats['pdfs_processed'] > 0:
            avg_time = self.stats['processing_time'] / self.stats['pdfs_processed']
            print(f"Average time per PDF: {avg_time:.2f} seconds")
        print("="*60)

def rebuild_indices(include_samples=True):
    """Main function to rebuild all search indices."""
    logger.info("Starting index rebuild process...")
    start_time = time.time()
    try:
        builder = IndexBuilder()

        # Process research papers
        documents = builder.process_research_papers()

        # Optionally add samples
        if include_samples:
            sample_docs = builder.add_sample_documents()
            documents.extend(sample_docs)
            logger.info(f"Added {len(sample_docs)} sample documents")

        if not documents:
            logger.warning("No documents found to index")
            return False

        # Build indices
        success = builder.build_indices(documents)

        # Stats + summary
        builder.stats['processing_time'] = time.time() - start_time
        builder.save_processing_stats()
        builder.print_summary()

        if success:
            logger.info("Index rebuild completed successfully!")
        else:
            logger.error("Index rebuild failed!")
        return success

    except Exception as e:
        logger.error(f"Index rebuild failed with exception: {str(e)}")
        return False

def main():
    """Command-line interface for the index builder."""
    import argparse
    parser = argparse.ArgumentParser(description='Build search indices for SkinScope AI')
    parser.add_argument('--no-samples', action='store_true', help='Skip adding sample documents')
    parser.add_argument('--verbose', '-v', action='store_true', help='Enable verbose logging')
    args = parser.parse_args()

    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    success = rebuild_indices(include_samples=not args.no_samples)
    if success:
        print("\n✅ Index build completed successfully!")
        sys.exit(0)
    else:
        print("\n❌ Index build failed!")
        sys.exit(1)

if __name__ == '__main__':
    main()
