#!/usr/bin/env python3
"""
Build Index Script

Builds/rebuilds FAISS and BM25 search indices from research papers.
Processes PDF files, extracts text, and creates searchable indices
for the ingredient analysis retrieval system.
"""

import os
import sys
import logging
import json
import time
from pathlib import Path

# Add the parent directory to sys.path to import services
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from services.config import Config
from services.pdf_service import PDFService
from services.retrieval.retrieval_service import RetrievalService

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
        self.retrieval_service = RetrievalService()
        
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
                doc_chunks = self.create_document_chunks(
                    pdf_path, text, metadata
                )
                
                documents.extend(doc_chunks)
                self.stats['pdfs_processed'] += 1
                self.stats['documents_created'] += len(doc_chunks)
                
                logger.info(f"Created {len(doc_chunks)} chunks from {os.path.basename(pdf_path)}")
                
            except Exception as e:
                logger.error(f"Failed to process {pdf_path}: {str(e)}")
                self.stats['pdfs_failed'] += 1
                continue
        
        logger.info(f"Processed {self.stats['pdfs_processed']} PDFs, "
                   f"created {self.stats['documents_created']} document chunks")
        
        return documents
    
    def create_document_chunks(self, pdf_path, text, metadata, chunk_size=1000, overlap=100):
        """Create searchable document chunks from PDF text."""
        
        filename = os.path.basename(pdf_path)
        title = metadata.get('title', filename)
        author = metadata.get('author', '')
        
        # Split text into chunks
        chunks = self.pdf_service.chunk_text(text, chunk_size, overlap)
        
        documents = []
        for i, chunk in enumerate(chunks):
            doc_id = f"{filename}_{i}"
            
            # Create document for indexing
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
                Clinical studies have shown that retinol can effectively reduce fine lines and improve skin texture. 
                However, retinoids can cause skin irritation, particularly during initial use. 
                Common side effects include redness, peeling, and increased photosensitivity. 
                Users should start with low concentrations and gradually increase usage. 
                Sunscreen use is mandatory when using retinol products due to increased UV sensitivity.
                Pregnant and nursing women should avoid retinoid products due to potential teratogenic effects.
                ''',
                'metadata': {
                    'source_type': 'sample',
                    'topic': 'retinol_safety',
                    'ingredient_class': 'anti_aging'
                }
            },
            {
                'id': 'sample_fragrance_allergens',
                'title': 'Common Fragrance Allergens in Cosmetics',
                'content': '''
                Fragrances are one of the most common causes of allergic contact dermatitis in cosmetic products.
                The European Union requires disclosure of 26 specific fragrance allergens when present above certain thresholds.
                Common allergens include linalool, limonene, citronellol, and geraniol.
                These compounds are found in both synthetic fragrances and natural essential oils.
                Patch testing is recommended for individuals with suspected fragrance allergies.
                Fragrance-free products are advised for sensitive skin types.
                Cross-reactivity between different fragrance compounds is common.
                ''',
                'metadata': {
                    'source_type': 'sample',
                    'topic': 'fragrance_allergens',
                    'ingredient_class': 'fragrance'
                }
            },
            {
                'id': 'sample_aha_safety',
                'title': 'Alpha Hydroxy Acids: Benefits and Safety Considerations',
                'content': '''
                Alpha hydroxy acids (AHAs) including glycolic acid and lactic acid are popular exfoliating ingredients.
                AHAs work by breaking down the bonds between dead skin cells, promoting cell turnover.
                Benefits include improved skin texture, reduced hyperpigmentation, and diminished fine lines.
                However, AHAs increase photosensitivity and can cause irritation, especially at higher concentrations.
                FDA studies have shown increased UV sensitivity lasting up to one week after discontinuation.
                Proper sun protection is essential when using AHA products.
                Concentrations above 10% should be used with caution and preferably under professional guidance.
                ''',
                'metadata': {
                    'source_type': 'sample',
                    'topic': 'aha_safety',
                    'ingredient_class': 'exfoliant'
                }
            },
            {
                'id': 'sample_niacinamide_benefits',
                'title': 'Niacinamide in Dermatological Applications',
                'content': '''
                Niacinamide (nicotinamide) is a form of vitamin B3 with proven benefits in dermatology.
                Clinical studies demonstrate effectiveness in treating acne, rosacea, and hyperpigmentation.
                Niacinamide helps regulate sebum production, making it beneficial for oily and acne-prone skin.
                Anti-inflammatory properties help reduce redness and irritation.
                Unlike many active ingredients, niacinamide is well-tolerated by most skin types.
                Concentrations of 2-5% are typically used in cosmetic formulations.
                Niacinamide can be safely combined with most other skincare ingredients.
                Studies show minimal side effects even with long-term use.
                ''',
                'metadata': {
                    'source_type': 'sample',
                    'topic': 'niacinamide_benefits',
                    'ingredient_class': 'anti_aging'
                }
            },
            {
                'id': 'sample_sulfate_irritation',
                'title': 'Sulfates in Personal Care: Irritation Potential',
                'content': '''
                Sodium lauryl sulfate (SLS) and sodium laureth sulfate (SLES) are common surfactants in cleansing products.
                These ingredients provide effective cleansing and foaming properties.
                However, sulfates can be irritating, particularly for sensitive skin types.
                SLS is more irritating than SLES due to its smaller molecular size and deeper skin penetration.
                Prolonged or frequent exposure can disrupt the skin barrier and cause dryness.
                Individuals with eczema or sensitive skin may benefit from sulfate-free formulations.
                Alternative surfactants include coco-glucoside, decyl glucoside, and sodium cocoyl isethionate.
                Concentration and contact time affect irritation potential.
                ''',
                'metadata': {
                    'source_type': 'sample',
                    'topic': 'sulfate_irritation',
                    'ingredient_class': 'surfactant'
                }
            },
            {
                'id': 'sample_hyaluronic_acid',
                'title': 'Hyaluronic Acid: Molecular Weight and Skin Penetration',
                'content': '''
                Hyaluronic acid is a powerful humectant capable of holding up to 1000 times its weight in water.
                Different molecular weights of hyaluronic acid provide different benefits.
                High molecular weight HA (1.5-1.8 MDa) forms a film on the skin surface, providing immediate hydration.
                Medium molecular weight HA penetrates into the epidermis, providing deeper hydration.
                Low molecular weight HA can reach the dermis but may cause inflammation in some individuals.
                Sodium hyaluronate, the salt form, is more stable and commonly used in cosmetics.
                HA is generally well-tolerated across all skin types with minimal risk of irritation.
                Optimal concentrations in cosmetic products range from 0.1% to 2%.
                ''',
                'metadata': {
                    'source_type': 'sample',
                    'topic': 'hyaluronic_acid',
                    'ingredient_class': 'humectant'
                }
            }
        ]
        
        logger.info(f"Adding {len(sample_docs)} sample documents")
        return sample_docs
    
    def build_indices(self, documents):
        """Build both BM25 and dense indices from documents."""
        
        if not documents:
            logger.error("No documents available for indexing")
            return False
        
        logger.info(f"Building indices from {len(documents)} documents")
        
        try:
            # Clear existing indices
            logger.info("Clearing existing indices...")
            self.retrieval_service.bm25_index.clear()
            self.retrieval_service.dense_index.clear()
            
            # Add documents to indices
            logger.info("Adding documents to indices...")
            success = self.retrieval_service.add_documents(documents)
            
            if not success:
                logger.error("Failed to add documents to indices")
                return False
            
            # Save indices
            logger.info("Saving indices to disk...")
            save_success = self.retrieval_service.save_indices()
            
            if not save_success:
                logger.error("Failed to save indices")
                return False
            
            # Get index statistics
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
    """
    Main function to rebuild all search indices.
    
    Args:
        include_samples: Whether to include sample documents
    
    Returns:
        Boolean indicating success
    """
    
    logger.info("Starting index rebuild process...")
    start_time = time.time()
    
    try:
        builder = IndexBuilder()
        
        # Process research papers
        documents = builder.process_research_papers()
        
        # Add sample documents if requested
        if include_samples:
            sample_docs = builder.add_sample_documents()
            documents.extend(sample_docs)
            logger.info(f"Added {len(sample_docs)} sample documents")
        
        if not documents:
            logger.warning("No documents found to index")
            return False
        
        # Build indices
        success = builder.build_indices(documents)
        
        # Update statistics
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
    parser.add_argument(
        '--no-samples', 
        action='store_true',
        help='Skip adding sample documents'
    )
    parser.add_argument(
        '--verbose', '-v',
        action='store_true',
        help='Enable verbose logging'
    )
    
    args = parser.parse_args()
    
    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)
    
    # Run the rebuild
    success = rebuild_indices(include_samples=not args.no_samples)
    
    if success:
        print("\n✅ Index build completed successfully!")
        sys.exit(0)
    else:
        print("\n❌ Index build failed!")
        sys.exit(1)

if __name__ == '__main__':
    main()
