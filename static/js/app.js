/**
 * SkinScope AI Frontend Application
 * Handles UI interactions, file uploads, SSE streaming, and result display
 */

class SkinScopeApp {
    constructor() {
        this.isAnalyzing = false;
        this.eventSource = null;
        this.currentRequestId = null;
        
        // UI Elements
        this.elements = {
            imageUpload: document.getElementById('imageUpload'),
            ingredientText: document.getElementById('ingredientText'),
            agenticMode: document.getElementById('agenticMode'),
            analyzeBtn: document.getElementById('analyzeBtn'),
            analyzeText: document.getElementById('analyzeText'),
            clearBtn: document.getElementById('clearBtn'),
            pdfUpload: document.getElementById('pdfUpload'),
            uploadPdfBtn: document.getElementById('uploadPdfBtn'),
            reindexBtn: document.getElementById('reindexBtn'),
            
            statusDisplay: document.getElementById('statusDisplay'),
            statusText: document.getElementById('statusText'),
            agenticProgress: document.getElementById('agenticProgress'),
            iterationInfo: document.getElementById('iterationInfo'),
            progressBar: document.getElementById('progressBar'),
            currentStep: document.getElementById('currentStep'),
            scoreDisplay: document.getElementById('scoreDisplay'),
            currentScore: document.getElementById('currentScore'),
            
            resultsContainer: document.getElementById('resultsContainer'),
            placeholder: document.getElementById('placeholder'),
            overallAssessment: document.getElementById('overallAssessment'),
            safetyIcon: document.getElementById('safetyIcon'),
            safetyRating: document.getElementById('safetyRating'),
            overallText: document.getElementById('overallText'),
            ingredientsAccordion: document.getElementById('ingredientsAccordion'),
            recommendationsCard: document.getElementById('recommendationsCard'),
            recommendationsBody: document.getElementById('recommendationsBody'),
            citationsCard: document.getElementById('citationsCard'),
            citationsBody: document.getElementById('citationsBody'),
            
            notificationToast: document.getElementById('notificationToast'),
            toastBody: document.getElementById('toastBody')
        };
        
        this.initializeEventListeners();
        this.initializeTooltips();
    }
    
    initializeEventListeners() {
        // Image upload handler
        this.elements.imageUpload.addEventListener('change', (e) => {
            this.handleImageUpload(e.target.files[0]);
        });
        
        // Main analysis button
        this.elements.analyzeBtn.addEventListener('click', () => {
            this.startAnalysis();
        });
        
        // Clear button
        this.elements.clearBtn.addEventListener('click', () => {
            this.clearAll();
        });
        
        // PDF upload button
        this.elements.uploadPdfBtn.addEventListener('click', () => {
            this.uploadPDF();
        });
        
        // Reindex button
        this.elements.reindexBtn.addEventListener('click', () => {
            this.reindexDocuments();
        });
        
        // Auto-resize textarea
        this.elements.ingredientText.addEventListener('input', () => {
            this.autoResizeTextarea(this.elements.ingredientText);
        });
        
        // Drag and drop for images
        this.setupDragAndDrop();
    }
    
    initializeTooltips() {
        // Initialize Bootstrap tooltips if needed
        const tooltipTriggerList = [].slice.call(document.querySelectorAll('[data-bs-toggle="tooltip"]'));
        tooltipTriggerList.map(function (tooltipTriggerEl) {
            return new bootstrap.Tooltip(tooltipTriggerEl);
        });
    }
    
    setupDragAndDrop() {
        const dropZone = this.elements.ingredientText.parentElement;
        
        ['dragenter', 'dragover', 'dragleave', 'drop'].forEach(eventName => {
            dropZone.addEventListener(eventName, (e) => {
                e.preventDefault();
                e.stopPropagation();
            });
        });
        
        ['dragenter', 'dragover'].forEach(eventName => {
            dropZone.addEventListener(eventName, () => {
                dropZone.classList.add('border-primary');
            });
        });
        
        ['dragleave', 'drop'].forEach(eventName => {
            dropZone.addEventListener(eventName, () => {
                dropZone.classList.remove('border-primary');
            });
        });
        
        dropZone.addEventListener('drop', (e) => {
            const files = e.dataTransfer.files;
            if (files.length > 0) {
                const file = files[0];
                if (file.type.startsWith('image/')) {
                    this.handleImageUpload(file);
                }
            }
        });
    }
    
    async handleImageUpload(file) {
        if (!file) return;
        
        if (!file.type.startsWith('image/')) {
            this.showNotification('Please select a valid image file', 'error');
            return;
        }
        
        this.showStatus('Processing image with OCR...', true);
        
        try {
            const formData = new FormData();
            formData.append('file', file);
            
            const response = await fetch('/upload', {
                method: 'POST',
                body: formData
            });
            
            const result = await response.json();
            
            if (response.ok) {
                this.elements.ingredientText.value = result.text;
                this.autoResizeTextarea(this.elements.ingredientText);
                this.showNotification('Image processed successfully!', 'success');
                this.hideStatus();
            } else {
                throw new Error(result.error || 'Upload failed');
            }
        } catch (error) {
            console.error('Upload error:', error);
            this.showNotification(`Upload failed: ${error.message}`, 'error');
            this.hideStatus();
        }
    }
    
    async uploadPDF() {
        const file = this.elements.pdfUpload.files[0];
        if (!file) {
            this.showNotification('Please select a PDF file', 'warning');
            return;
        }
        
        if (file.type !== 'application/pdf') {
            this.showNotification('Please select a valid PDF file', 'error');
            return;
        }
        
        this.showStatus('Uploading and indexing research paper...', true);
        
        try {
            const formData = new FormData();
            formData.append('file', file);
            
            const response = await fetch('/upload_research', {
                method: 'POST',
                body: formData
            });
            
            const result = await response.json();
            
            if (response.ok) {
                this.showNotification(result.message, 'success');
                this.elements.pdfUpload.value = '';
            } else {
                throw new Error(result.error || 'PDF upload failed');
            }
        } catch (error) {
            console.error('PDF upload error:', error);
            this.showNotification(`PDF upload failed: ${error.message}`, 'error');
        } finally {
            this.hideStatus();
        }
    }
    
    async reindexDocuments() {
        if (!confirm('This will rebuild the search indices from all research papers. Continue?')) {
            return;
        }
        
        this.showStatus('Rebuilding search indices...', true);
        
        try {
            const response = await fetch('/reindex', {
                method: 'POST'
            });
            
            const result = await response.json();
            
            if (response.ok) {
                this.showNotification(result.message, 'success');
            } else {
                throw new Error(result.error || 'Reindexing failed');
            }
        } catch (error) {
            console.error('Reindex error:', error);
            this.showNotification(`Reindexing failed: ${error.message}`, 'error');
        } finally {
            this.hideStatus();
        }
    }
    
    startAnalysis() {
        const text = this.elements.ingredientText.value.trim();
        
        if (!text) {
            this.showNotification('Please enter ingredients to analyze', 'warning');
            return;
        }
        
        if (this.isAnalyzing) {
            this.stopAnalysis();
            return;
        }
        
        this.isAnalyzing = true;
        this.updateAnalyzeButton(true);
        this.clearResults();
        this.hideElements([this.elements.placeholder]);
        
        const useAgentic = this.elements.agenticMode.checked;
        
        if (useAgentic) {
            this.showElements([this.elements.agenticProgress]);
            this.resetAgenticProgress();
        }
        
        this.showStatus('Starting analysis...', true);
        this.streamAnalysis(text, useAgentic);
    }
    
    streamAnalysis(text, useAgentic) {
        const url = '/analyze';
        const data = {
            text: text,
            agentic: useAgentic
        };
        
        // Close existing connection
        if (this.eventSource) {
            this.eventSource.close();
        }
        
        // Start Server-Sent Events stream
        fetch(url, {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json',
            },
            body: JSON.stringify(data)
        }).then(response => {
            if (!response.ok) {
                throw new Error(`HTTP ${response.status}: ${response.statusText}`);
            }
            
            const reader = response.body.getReader();
            const decoder = new TextDecoder();
            
            const readStream = () => {
                reader.read().then(({ done, value }) => {
                    if (done) {
                        this.handleAnalysisComplete();
                        return;
                    }
                    
                    const chunk = decoder.decode(value);
                    const lines = chunk.split('\n');
                    
                    for (const line of lines) {
                        if (line.startsWith('data: ')) {
                            try {
                                const data = JSON.parse(line.slice(6));
                                this.handleSSEMessage(data);
                            } catch (e) {
                                console.warn('Failed to parse SSE message:', line);
                            }
                        }
                    }
                    
                    readStream();
                }).catch(error => {
                    console.error('Stream reading error:', error);
                    this.handleAnalysisError(error);
                });
            };
            
            readStream();
        }).catch(error => {
            console.error('Analysis request error:', error);
            this.handleAnalysisError(error);
        });
    }
    
    handleSSEMessage(data) {
        const type = data.type;
        
        switch (type) {
            case 'status':
                this.showStatus(data.message, true);
                break;
                
            case 'iteration_start':
                this.handleIterationStart(data);
                break;
                
            case 'step':
                this.handleStep(data);
                break;
                
            case 'iteration_complete':
                this.handleIterationComplete(data);
                break;
                
            case 'query_rewritten':
                this.handleQueryRewritten(data);
                break;
                
            case 'stopping':
                this.handleStopping(data);
                break;
                
            case 'result':
                this.handleAnalysisResult(data.data);
                break;
                
            case 'complete':
                this.handleAnalysisComplete();
                break;
                
            case 'error':
                this.handleAnalysisError(new Error(data.message));
                break;
                
            default:
                console.log('Unknown SSE message type:', type, data);
        }
    }
    
    handleIterationStart(data) {
        const iteration = data.iteration;
        const maxIterations = 3; // From config
        
        this.elements.iterationInfo.textContent = `Iteration ${iteration} of ${maxIterations}`;
        
        const progress = ((iteration - 1) / maxIterations) * 100;
        this.elements.progressBar.style.width = `${progress}%`;
        
        this.elements.currentStep.textContent = data.message || `Starting iteration ${iteration}...`;
        
        if (data.query) {
            console.log('Current query:', data.query);
        }
    }
    
    handleStep(data) {
        const stepMap = {
            'source_picking': 'Selecting retrieval strategy',
            'retrieval': 'Searching research database',
            'analysis': 'Analyzing ingredients with AI',
            'criticism': 'Evaluating analysis quality',
            'rewriting': 'Improving query for next iteration'
        };
        
        const stepText = stepMap[data.step] || data.message || 'Processing...';
        this.elements.currentStep.textContent = stepText;
    }
    
    handleIterationComplete(data) {
        const score = data.score || 0;
        const threshold = data.threshold || 0.7;
        
        this.elements.currentScore.textContent = score.toFixed(2);
        this.showElements([this.elements.scoreDisplay]);
        
        // Update progress
        const progress = (data.iteration / 3) * 100;
        this.elements.progressBar.style.width = `${progress}%`;
        
        // Show feedback if available
        if (data.feedback) {
            console.log('Iteration feedback:', data.feedback);
        }
        
        // Color code the score
        const scoreClass = score >= threshold ? 'text-success' : score >= 0.5 ? 'text-warning' : 'text-danger';
        this.elements.currentScore.className = scoreClass;
    }
    
    handleQueryRewritten(data) {
        this.elements.currentStep.textContent = 'Query improved for better evidence retrieval';
        console.log('Query rewritten for iteration:', data.iteration);
    }
    
    handleStopping(data) {
        this.elements.currentStep.textContent = `Analysis complete: ${data.reason}`;
        console.log('Stopping reason:', data.reason, 'Final score:', data.final_score);
    }
    
    handleAnalysisResult(result) {
        this.hideStatus();
        this.hideElements([this.elements.agenticProgress]);
        this.showElements([this.elements.resultsContainer]);
        
        this.displayResults(result);
        this.showNotification('Analysis completed!', 'success');
    }
    
    handleAnalysisComplete() {
        this.isAnalyzing = false;
        this.updateAnalyzeButton(false);
        this.hideStatus();
        
        if (this.eventSource) {
            this.eventSource.close();
            this.eventSource = null;
        }
    }
    
    handleAnalysisError(error) {
        console.error('Analysis error:', error);
        this.isAnalyzing = false;
        this.updateAnalyzeButton(false);
        this.hideStatus();
        this.hideElements([this.elements.agenticProgress]);
        this.showElements([this.elements.placeholder]);
        
        this.showNotification(`Analysis failed: ${error.message}`, 'error');
        
        if (this.eventSource) {
            this.eventSource.close();
            this.eventSource = null;
        }
    }
    
    displayResults(result) {
        // Overall assessment
        this.displayOverallAssessment(result);
        
        // Individual ingredients
        this.displayIngredients(result.ingredients || []);
        
        // Recommendations
        if (result.recommendations) {
            this.displayRecommendations(result.recommendations);
        }
        
        // Citations
        if (result.citations && result.citations.length > 0) {
            this.displayCitations(result.citations);
        }
    }
    
    displayOverallAssessment(result) {
        const rating = result.overall_safety_rating || 'UNKNOWN';
        const assessment = result.overall_assessment || 'No assessment available';
        
        // Update rating text and icon
        this.elements.safetyRating.textContent = rating;
        this.elements.overallText.textContent = assessment;
        
        // Update styling based on rating
        const alertElement = this.elements.overallAssessment;
        alertElement.className = 'alert'; // Reset classes
        
        let iconName = 'shield';
        switch (rating) {
            case 'SAFE':
                alertElement.classList.add('safety-safe');
                iconName = 'shield-check';
                break;
            case 'CAUTION':
                alertElement.classList.add('safety-caution');
                iconName = 'alert-triangle';
                break;
            case 'AVOID':
                alertElement.classList.add('safety-avoid');
                iconName = 'shield-x';
                break;
            default:
                alertElement.classList.add('alert-secondary');
                iconName = 'help-circle';
        }
        
        // Update Feather icon
        this.elements.safetyIcon.setAttribute('data-feather', iconName);
        feather.replace();
    }
    
    displayIngredients(ingredients) {
        this.elements.ingredientsAccordion.innerHTML = '';
        
        ingredients.forEach((ingredient, index) => {
            const accordionItem = this.createIngredientAccordionItem(ingredient, index);
            this.elements.ingredientsAccordion.appendChild(accordionItem);
        });
    }
    
    createIngredientAccordionItem(ingredient, index) {
        const item = document.createElement('div');
        item.className = 'accordion-item ingredient-card';
        
        const safety = ingredient.safety || {};
        const rating = safety.rating || 'UNKNOWN';
        const concerns = safety.concerns || [];
        const benefits = safety.benefits || [];
        const notes = safety.notes || '';
        
        // Determine badge class
        let badgeClass = 'badge-secondary';
        let statusDot = 'info';
        switch (rating) {
            case 'SAFE':
                badgeClass = 'badge-safe';
                statusDot = 'success';
                break;
            case 'CAUTION':
                badgeClass = 'badge-caution';
                statusDot = 'warning';
                break;
            case 'AVOID':
                badgeClass = 'badge-avoid';
                statusDot = 'danger';
                break;
        }
        
        item.innerHTML = `
            <h2 class="accordion-header">
                <button class="accordion-button collapsed" type="button" 
                        data-bs-toggle="collapse" data-bs-target="#ingredient-${index}">
                    <div class="d-flex align-items-center w-100">
                        <div class="flex-grow-1">
                            <div class="ingredient-name">${this.escapeHtml(ingredient.name)}</div>
                            <div class="ingredient-inci">${this.escapeHtml(ingredient.inci_name)}</div>
                            ${ingredient.purpose ? `<div class="ingredient-purpose">${this.escapeHtml(ingredient.purpose)}</div>` : ''}
                        </div>
                        <div class="ms-2">
                            <span class="status-dot ${statusDot}"></span>
                            <span class="badge ${badgeClass}">${rating}</span>
                        </div>
                    </div>
                </button>
            </h2>
            <div id="ingredient-${index}" class="accordion-collapse collapse">
                <div class="accordion-body">
                    ${notes ? `<div class="mb-3"><strong>Analysis:</strong><br>${this.escapeHtml(notes)}</div>` : ''}
                    
                    ${concerns.length > 0 ? `
                        <div class="mb-3">
                            <strong class="text-warning">
                                <i data-feather="alert-triangle" class="me-1"></i>
                                Concerns:
                            </strong>
                            <ul class="mt-1 mb-0">
                                ${concerns.map(concern => `<li>${this.escapeHtml(concern)}</li>`).join('')}
                            </ul>
                        </div>
                    ` : ''}
                    
                    ${benefits.length > 0 ? `
                        <div class="mb-3">
                            <strong class="text-success">
                                <i data-feather="check-circle" class="me-1"></i>
                                Benefits:
                            </strong>
                            <ul class="mt-1 mb-0">
                                ${benefits.map(benefit => `<li>${this.escapeHtml(benefit)}</li>`).join('')}
                            </ul>
                        </div>
                    ` : ''}
                    
                    ${ingredient.citation_ids && ingredient.citation_ids.length > 0 ? `
                        <div class="small text-muted">
                            <strong>Citations:</strong> ${ingredient.citation_ids.join(', ')}
                        </div>
                    ` : ''}
                </div>
            </div>
        `;
        
        return item;
    }
    
    displayRecommendations(recommendations) {
        const skinTypes = recommendations.skin_types || {};
        const usageNotes = recommendations.usage_notes || '';
        const alternatives = recommendations.alternatives || '';
        
        let content = '';
        
        // Skin type recommendations
        if (Object.keys(skinTypes).length > 0) {
            content += '<h6 class="mb-3"><i data-feather="users" class="me-2"></i>Skin Type Recommendations</h6>';
            
            Object.entries(skinTypes).forEach(([skinType, recommendation]) => {
                if (recommendation) {
                    content += `
                        <div class="skin-type-rec">
                            <div class="skin-type-label">${skinType.replace('_', ' ')} Skin:</div>
                            <div class="small">${this.escapeHtml(recommendation)}</div>
                        </div>
                    `;
                }
            });
        }
        
        // Usage notes
        if (usageNotes) {
            content += `
                <h6 class="mb-2 mt-3"><i data-feather="info" class="me-2"></i>Usage Notes</h6>
                <div class="mb-3">${this.escapeHtml(usageNotes)}</div>
            `;
        }
        
        // Alternatives
        if (alternatives) {
            content += `
                <h6 class="mb-2"><i data-feather="repeat" class="me-2"></i>Alternatives</h6>
                <div>${this.escapeHtml(alternatives)}</div>
            `;
        }
        
        if (content) {
            this.elements.recommendationsBody.innerHTML = content;
            this.showElements([this.elements.recommendationsCard]);
            feather.replace();
        }
    }
    
    displayCitations(citations) {
        let content = '';
        
        citations.forEach((citation, index) => {
            content += `
                <div class="citation-item">
                    <div class="citation-title">${this.escapeHtml(citation.title)}</div>
                    <div class="citation-relevance">${this.escapeHtml(citation.relevance)}</div>
                </div>
            `;
        });
        
        this.elements.citationsBody.innerHTML = content;
        this.showElements([this.elements.citationsCard]);
    }
    
    clearResults() {
        this.hideElements([
            this.elements.resultsContainer,
            this.elements.recommendationsCard,
            this.elements.citationsCard,
            this.elements.agenticProgress
        ]);
        this.elements.ingredientsAccordion.innerHTML = '';
        this.elements.recommendationsBody.innerHTML = '';
        this.elements.citationsBody.innerHTML = '';
    }
    
    clearAll() {
        this.elements.ingredientText.value = '';
        this.elements.imageUpload.value = '';
        this.autoResizeTextarea(this.elements.ingredientText);
        this.clearResults();
        this.showElements([this.elements.placeholder]);
        this.hideStatus();
    }
    
    stopAnalysis() {
        if (this.eventSource) {
            this.eventSource.close();
            this.eventSource = null;
        }
        
        this.isAnalyzing = false;
        this.updateAnalyzeButton(false);
        this.hideStatus();
        this.hideElements([this.elements.agenticProgress]);
        this.showNotification('Analysis stopped', 'info');
    }
    
    updateAnalyzeButton(analyzing) {
        if (analyzing) {
            this.elements.analyzeText.textContent = 'Stop Analysis';
            this.elements.analyzeBtn.classList.remove('btn-primary');
            this.elements.analyzeBtn.classList.add('btn-danger');
        } else {
            this.elements.analyzeText.textContent = 'Analyze Ingredients';
            this.elements.analyzeBtn.classList.remove('btn-danger');
            this.elements.analyzeBtn.classList.add('btn-primary');
        }
    }
    
    resetAgenticProgress() {
        this.elements.iterationInfo.textContent = 'Starting agentic workflow...';
        this.elements.progressBar.style.width = '0%';
        this.elements.currentStep.textContent = 'Initializing...';
        this.elements.currentScore.textContent = '0.0';
        this.hideElements([this.elements.scoreDisplay]);
    }
    
    showStatus(message, loading = false) {
        this.elements.statusText.textContent = message;
        
        const spinner = this.elements.statusDisplay.querySelector('.spinner-border');
        if (loading) {
            spinner.style.display = 'inline-block';
        } else {
            spinner.style.display = 'none';
        }
        
        this.showElements([this.elements.statusDisplay]);
    }
    
    hideStatus() {
        this.hideElements([this.elements.statusDisplay]);
    }
    
    showElements(elements) {
        elements.forEach(element => {
            if (element) {
                element.classList.remove('d-none');
                element.style.display = '';
            }
        });
    }
    
    hideElements(elements) {
        elements.forEach(element => {
            if (element) {
                element.classList.add('d-none');
            }
        });
    }
    
    autoResizeTextarea(textarea) {
        textarea.style.height = 'auto';
        textarea.style.height = textarea.scrollHeight + 'px';
    }
    
    showNotification(message, type = 'info') {
        this.elements.toastBody.textContent = message;
        
        // Update toast styling based on type
        const toast = this.elements.notificationToast;
        const header = toast.querySelector('.toast-header');
        
        // Reset classes
        header.classList.remove('bg-primary', 'bg-success', 'bg-warning', 'bg-danger', 'bg-info');
        
        switch (type) {
            case 'success':
                header.classList.add('bg-success');
                break;
            case 'warning':
                header.classList.add('bg-warning');
                break;
            case 'error':
                header.classList.add('bg-danger');
                break;
            default:
                header.classList.add('bg-info');
        }
        
        const bsToast = new bootstrap.Toast(toast);
        bsToast.show();
    }
    
    escapeHtml(text) {
        const div = document.createElement('div');
        div.textContent = text;
        return div.innerHTML;
    }
}

// Initialize the application when DOM is loaded
document.addEventListener('DOMContentLoaded', () => {
    window.skinScopeApp = new SkinScopeApp();
});

// Global utility functions for debugging
window.skinScopeDebug = {
    testNotification: (message, type) => {
        window.skinScopeApp.showNotification(message, type);
    },
    
    testSSE: () => {
        const testData = {
            type: 'result',
            data: {
                overall_safety_rating: 'CAUTION',
                overall_assessment: 'This product contains some ingredients that may cause irritation in sensitive individuals.',
                ingredients: [
                    {
                        name: 'Fragrance',
                        inci_name: 'Parfum',
                        purpose: 'Scenting agent',
                        safety: {
                            rating: 'CAUTION',
                            concerns: ['Potential allergen', 'May cause irritation'],
                            benefits: ['Improves user experience'],
                            notes: 'Common cause of contact dermatitis. Patch test recommended.'
                        },
                        citation_ids: ['study_1', 'study_2']
                    }
                ],
                recommendations: {
                    skin_types: {
                        sensitive: 'Avoid or patch test first',
                        normal: 'Generally safe for most people'
                    },
                    usage_notes: 'Discontinue use if irritation occurs'
                },
                citations: [
                    {
                        id: 'study_1',
                        title: 'Contact Dermatitis and Fragrances',
                        relevance: 'Discusses fragrance-related skin reactions'
                    }
                ]
            }
        };
        
        window.skinScopeApp.handleAnalysisResult(testData.data);
    }
};
