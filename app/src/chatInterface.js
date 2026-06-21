// Chat UI components for contextual hints
import { analyticsService } from './analyticsService.js';

// Map question types -> RPG skill-check identity (display layer only;
// the underlying types and prompts in conversationManager.js are unchanged).
const INQUIRE_MAP = {
  part_of_speech: { tag: 'GRAMMAR',   action: 'Probe its function.' },
  sentence_role:  { tag: 'STRUCTURE', action: 'Trace its role.' },
  word_category:  { tag: 'NATURE',    action: 'Discern its kind.' },
  synonym:        { tag: 'LEXICON',   action: 'Summon a kindred word.' },
};

class ChatUI {
  constructor(gameLogic) {
    this.game = gameLogic;
    this.activeChatBlank = null;
    this.chatModal = null;
    this.isOpen = false;
    this.messageHistory = new Map(); // blankId -> array of messages for persistent history
    this.analytics = analyticsService;
    this.setupChatModal();
  }

  // Create and setup chat modal (built via createElement; no innerHTML)
  setupChatModal() {
    const SVG_NS = 'http://www.w3.org/2000/svg';

    const backdrop = document.createElement('div');
    backdrop.id = 'chat-modal';
    backdrop.className = 'fixed inset-0 bg-black bg-opacity-50 z-50 hidden flex items-center justify-center';

    const dialog = document.createElement('div');
    dialog.className = 'bg-white rounded-lg shadow-xl max-w-md w-full mx-4 max-h-[80vh] flex flex-col';

    // Header
    const header = document.createElement('div');
    header.className = 'flex items-center justify-between p-4 border-b';

    const title = document.createElement('h3');
    title.id = 'chat-title';
    title.className = 'text-lg font-semibold text-gray-900';
    title.textContent = 'INQUIRE · word #1';

    const closeBtn = document.createElement('button');
    closeBtn.id = 'chat-close';
    closeBtn.className = 'text-gray-400 hover:text-gray-600';
    closeBtn.setAttribute('aria-label', 'Close inquiry');

    const svg = document.createElementNS(SVG_NS, 'svg');
    svg.setAttribute('class', 'w-6 h-6');
    svg.setAttribute('fill', 'none');
    svg.setAttribute('stroke', 'currentColor');
    svg.setAttribute('viewBox', '0 0 24 24');
    const path = document.createElementNS(SVG_NS, 'path');
    path.setAttribute('stroke-linecap', 'round');
    path.setAttribute('stroke-linejoin', 'round');
    path.setAttribute('stroke-width', '2');
    path.setAttribute('d', 'M6 18L18 6M6 6l12 12');
    svg.appendChild(path);
    closeBtn.appendChild(svg);

    header.appendChild(title);
    header.appendChild(closeBtn);

    // Messages / transcript area
    const messages = document.createElement('div');
    messages.id = 'chat-messages';
    messages.className = 'flex-1 overflow-y-auto p-4 min-h-[200px] max-h-[400px]';

    const intro = document.createElement('div');
    intro.className = 'text-center text-gray-500 text-sm';
    intro.textContent = 'Consult the Cluemaster — choose a skill check below.';
    messages.appendChild(intro);

    // Inquiry panel (RPG skill-check redesign — replaces the prior <select> dropdown)
    const inquiryPanel = document.createElement('div');
    inquiryPanel.className = 'inquiry-panel';

    const heading = document.createElement('div');
    heading.className = 'inquiry-heading';
    heading.textContent = 'Skill Checks';

    const list = document.createElement('ol');
    list.id = 'inquiry-list';
    list.className = 'skill-list';
    list.setAttribute('role', 'menu');

    inquiryPanel.appendChild(heading);
    inquiryPanel.appendChild(list);

    dialog.appendChild(header);
    dialog.appendChild(messages);
    dialog.appendChild(inquiryPanel);
    backdrop.appendChild(dialog);

    document.body.appendChild(backdrop);

    this.chatModal = backdrop;
    this.setupEventListeners();
  }

  // Setup event listeners for chat modal
  setupEventListeners() {
    const closeBtn = document.getElementById('chat-close');

    closeBtn.addEventListener('click', () => this.closeChat());
    this.chatModal.addEventListener('click', (e) => {
      if (e.target === this.chatModal) this.closeChat();
    });

    document.addEventListener('keydown', (e) => {
      if (e.key === 'Escape' && this.isOpen) this.closeChat();
    });
  }

  // Open chat for specific blank
  async openChat(blankIndex) {
    this.activeChatBlank = blankIndex;
    this.isOpen = true;

    const title = document.getElementById('chat-title');
    title.textContent = `INQUIRE · word #${blankIndex + 1}`;

    this.restoreMessages(blankIndex);
    this.loadInquiryChoices();

    this.chatModal.classList.remove('hidden');
  }

  // Close chat modal
  closeChat() {
    this.isOpen = false;
    this.chatModal.classList.add('hidden');
    this.activeChatBlank = null;
  }

  // Clear messages and show intro
  clearMessages() {
    const messagesContainer = document.getElementById('chat-messages');
    while (messagesContainer.firstChild) messagesContainer.removeChild(messagesContainer.firstChild);

    const intro = document.createElement('div');
    intro.className = 'text-center text-gray-500 text-sm mb-4';
    intro.style.fontStyle = 'italic';
    intro.textContent = 'Consult the Cluemaster — choose a skill check below.';
    messagesContainer.appendChild(intro);
  }

  // Restore messages for a specific blank or show intro
  restoreMessages(blankIndex) {
    const messagesContainer = document.getElementById('chat-messages');
    const blankId = `blank_${blankIndex}`;
    const history = this.messageHistory.get(blankId);

    if (history && history.length > 0) {
      while (messagesContainer.firstChild) messagesContainer.removeChild(messagesContainer.firstChild);
      history.forEach(msg => {
        this.displayMessage(msg.sender, msg.content, msg.isUser, msg.skillType);
      });
    } else {
      this.clearMessages();
    }
  }

  // Display a message without storing it (used for restoration AND live display).
  // When skillType is provided, renders the RPG-themed row; otherwise falls back
  // to the existing Tailwind bubble (used for error messages without a skill context).
  displayMessage(sender, content, isUser, skillType) {
    const messagesContainer = document.getElementById('chat-messages');
    const meta = skillType ? INQUIRE_MAP[skillType] : null;

    if (skillType && isUser) {
      // "You" line with [SKILL] prefix — the player's chosen inquiry
      const line = document.createElement('div');
      line.className = 'you-line';

      const prefix = document.createElement('span');
      prefix.className = 'skill-prefix';
      prefix.textContent = (meta && meta.tag) || String(skillType).toUpperCase();

      const text = document.createElement('span');
      text.textContent = (meta && meta.action) || content;

      line.appendChild(prefix);
      line.appendChild(text);
      messagesContainer.appendChild(line);
    } else if (skillType && !isUser) {
      // Cluemaster dialogue response — framed, tagged, slide-in
      const wrap = document.createElement('div');
      wrap.className = 'dialogue-response';

      const speaker = document.createElement('div');
      speaker.className = 'speaker';

      const speakerName = document.createElement('span');
      speakerName.textContent = sender;
      speaker.appendChild(speakerName);

      const tag = document.createElement('span');
      tag.className = 'tag';
      tag.textContent = (meta && meta.tag) || String(skillType).toUpperCase();
      speaker.appendChild(tag);

      const body = document.createElement('div');
      body.className = 'body';
      body.textContent = content;

      wrap.appendChild(speaker);
      wrap.appendChild(body);
      messagesContainer.appendChild(wrap);
    } else {
      // Fallback: error or non-skill messages keep the original Tailwind bubble
      const outer = document.createElement('div');
      outer.className = 'mb-3 ' + (isUser ? 'flex justify-end' : 'flex justify-start');

      const bubble = document.createElement('div');
      bubble.className = (isUser ? 'bg-blue-500 text-white' : 'bg-gray-100 text-gray-900') + ' rounded-lg px-3 py-2 max-w-[80%]';

      const senderEl = document.createElement('div');
      senderEl.className = 'text-xs font-medium mb-1';
      senderEl.textContent = isUser ? 'You' : sender;

      const contentEl = document.createElement('div');
      contentEl.className = 'text-sm';
      contentEl.textContent = content;

      bubble.appendChild(senderEl);
      bubble.appendChild(contentEl);
      outer.appendChild(bubble);
      messagesContainer.appendChild(outer);
    }

    messagesContainer.scrollTop = messagesContainer.scrollHeight;
  }

  // Clear all chat history (called when round ends)
  clearChatHistory() {
    this.messageHistory.clear();
  }

  // Build the inquiry panel rows from getSuggestedQuestionsForBlank.
  // Used (consulted) questions render with the .used state. A single delegated
  // click listener is attached once via the data-listener-bound marker on the <ol>.
  loadInquiryChoices() {
    const list = document.getElementById('inquiry-list');
    const questions = this.game.getSuggestedQuestionsForBlank(this.activeChatBlank);

    while (list.firstChild) list.removeChild(list.firstChild);

    questions.forEach(question => {
      const meta = INQUIRE_MAP[question.type] || {
        tag: String(question.type || '').toUpperCase(),
        action: question.text
      };

      const li = document.createElement('li');

      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'skill-choice' + (question.used ? ' used' : '');
      btn.dataset.type = question.type;
      if (question.used) btn.setAttribute('aria-disabled', 'true');

      const chevron = document.createElement('span');
      chevron.className = 'chevron';
      chevron.setAttribute('aria-hidden', 'true');
      chevron.textContent = '▸';

      const tag = document.createElement('span');
      tag.className = 'skill-tag';
      tag.textContent = meta.tag;

      const action = document.createElement('span');
      action.className = 'skill-action';
      action.textContent = meta.action;

      btn.appendChild(chevron);
      btn.appendChild(tag);
      btn.appendChild(action);
      li.appendChild(btn);
      list.appendChild(li);
    });

    if (!list.dataset.listenerBound) {
      list.addEventListener('click', (e) => {
        const btn = e.target.closest('.skill-choice');
        if (!btn || btn.classList.contains('used')) return;
        this.askQuestion(btn.dataset.type);
      });
      list.dataset.listenerBound = 'true';
    }
  }

  // Ask a specific question (delegates to game.askQuestionAboutBlank)
  async askQuestion(questionType) {
    if (this.activeChatBlank === null) return;

    const currentInput = this.getCurrentBlankInput();

    const questions = this.game.getSuggestedQuestionsForBlank(this.activeChatBlank);
    const selectedQuestion = questions.find(q => q.type === questionType);
    const questionText = selectedQuestion ? selectedQuestion.text : this.getQuestionText(questionType);

    this.addMessageToChat('You', questionText, true, questionType);
    this.showTypingIndicator(questionType);

    try {
      const response = await this.game.askQuestionAboutBlank(
        this.activeChatBlank,
        questionType,
        currentInput
      );

      this.hideTypingIndicator();

      if (response.success) {
        const responseText = typeof response.response === 'string'
          ? response.response
          : response.response.response || 'Sorry, I had trouble with that question.';
        this.addMessageToChat('Cluemaster', responseText, false, questionType);

        this.analytics.recordHint(this.activeChatBlank, questionType);

        // Refresh skill choices to show this one as consulted
        this.loadInquiryChoices();
      } else {
        this.addMessageToChat('Cluemaster', response.message || 'Sorry, I had trouble with that question.', false);
      }

    } catch (error) {
      this.hideTypingIndicator();
      console.error('Chat error:', error);
      this.addMessageToChat('Cluemaster', 'Sorry, I encountered an error. Please try again.', false);
    }
  }

  // Legacy fallback text (kept for any callers passing alt question types)
  getQuestionText(questionType) {
    const questions = {
      'grammar': 'What type of word is this?',
      'meaning': 'What does this word mean?',
      'context': 'Why does this word fit here?',
      'clue': 'Give me a clue'
    };
    return questions[questionType] || questions['clue'];
  }

  // Get current input for the active blank
  getCurrentBlankInput() {
    const input = document.querySelector(`input[data-blank-index="${this.activeChatBlank}"]`);
    return input ? input.value.trim() : '';
  }

  // Add message to chat display and store in history (with skillType for replay)
  addMessageToChat(sender, content, isUser, skillType) {
    if (this.activeChatBlank !== null) {
      const blankId = `blank_${this.activeChatBlank}`;
      if (!this.messageHistory.has(blankId)) {
        this.messageHistory.set(blankId, []);
      }

      const displaySender = sender === 'Tutor' ? 'Cluemaster' : sender;

      this.messageHistory.get(blankId).push({
        sender: displaySender,
        content: content,
        isUser: isUser,
        skillType: skillType,
        timestamp: Date.now()
      });
    }

    this.displayMessage(sender === 'Tutor' ? 'Cluemaster' : sender, content, isUser, skillType);
  }

  // Typing indicator — rendered as a dialogue-response in-flight so the
  // [SKILL] tag is visible while the model is responding
  showTypingIndicator(skillType) {
    const messagesContainer = document.getElementById('chat-messages');
    const meta = skillType ? INQUIRE_MAP[skillType] : null;

    const wrap = document.createElement('div');
    wrap.id = 'typing-indicator';
    wrap.className = 'dialogue-response';

    const speaker = document.createElement('div');
    speaker.className = 'speaker';

    const speakerName = document.createElement('span');
    speakerName.textContent = 'Cluemaster';
    speaker.appendChild(speakerName);

    if (meta) {
      const tag = document.createElement('span');
      tag.className = 'tag';
      tag.textContent = meta.tag;
      speaker.appendChild(tag);
    }

    const body = document.createElement('div');
    body.className = 'body';

    const dots = document.createElement('span');
    dots.className = 'typing-dots';
    for (let i = 0; i < 3; i++) {
      const d = document.createElement('span');
      d.textContent = '.';
      dots.appendChild(d);
    }
    body.appendChild(dots);

    wrap.appendChild(speaker);
    wrap.appendChild(body);
    messagesContainer.appendChild(wrap);
    messagesContainer.scrollTop = messagesContainer.scrollHeight;
  }

  // Hide typing indicator
  hideTypingIndicator() {
    const indicator = document.getElementById('typing-indicator');
    if (indicator) indicator.remove();
  }

  // Escape HTML to prevent XSS (kept for any external callers)
  escapeHtml(text) {
    const div = document.createElement('div');
    div.textContent = text;
    return div.innerHTML;
  }

  // Setup chat buttons for blanks
  setupChatButtons() {
    document.querySelectorAll('.chat-button').forEach(btn => {
      btn.replaceWith(btn.cloneNode(true));
    });

    document.querySelectorAll('.chat-button').forEach(btn => {
      btn.addEventListener('click', (e) => {
        e.preventDefault();
        e.stopPropagation();
        const blankIndex = parseInt(btn.dataset.blankIndex);
        this.openChat(blankIndex);
      });
    });
  }
}

export default ChatUI;
