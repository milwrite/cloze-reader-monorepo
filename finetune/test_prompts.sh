#!/bin/bash
# Test prompts for the fine-tuned cloze-reader model

API="http://localhost:8000/api/ai/chat"

echo "==============================================="
echo "TEST 1: Word Selection"
echo "==============================================="
curl -s -X POST "$API" \
  -H "Content-Type: application/json" \
  -d '{
    "messages": [
      {"role": "system", "content": "Select words for a cloze exercise. Return ONLY a JSON array of words, nothing else."},
      {"role": "user", "content": "Select 2 medium words (4-12 letters) from this passage.\n\nPASSAGE: It is a truth universally acknowledged, that a single man in possession of a good fortune, must be in want of a wife. However little known the feelings or views of such a man may be on his first entering a neighbourhood, this truth is so well fixed in the minds of the surrounding families, that he is considered as the rightful property of some one or other of their daughters."}
    ],
    "max_tokens": 100
  }' | jq '.choices[0].message.content'

echo ""
echo "==============================================="
echo "TEST 2: Contextual Hints"
echo "==============================================="
curl -s -X POST "$API" \
  -H "Content-Type: application/json" \
  -d '{
    "messages": [
      {"role": "system", "content": "Generate four Socratic hints for a hidden word in a cloze exercise. Do NOT reveal the word. Format: part_of_speech, sentence_role, word_category, synonym."},
      {"role": "user", "content": "The hidden word is \"contemplation\". Passage: He sat in contemplation of the vast ocean before him, his mind wandering through infinite possibilities.\n\nProvide hints (15-25 words total) that guide toward the answer without revealing it."}
    ],
    "max_tokens": 150
  }' | jq '.choices[0].message.content'

echo ""
echo "==============================================="
echo "TEST 3: Literary Contextualization"
echo "==============================================="
curl -s -X POST "$API" \
  -H "Content-Type: application/json" \
  -d '{
    "messages": [
      {"role": "system", "content": "Provide a single contextual insight about the passage: historical context, literary technique, thematic observation, or relevant fact. Be specific and concise."},
      {"role": "user", "content": "From \"A Tale of Two Cities\" by Charles Dickens:\n\nIt was the best of times, it was the worst of times, it was the age of wisdom, it was the age of foolishness, it was the epoch of belief, it was the epoch of incredulity, it was the season of Light, it was the season of Darkness, it was the spring of hope, it was the winter of despair, we had everything before us, we had nothing before us, we were all going direct to Heaven, we were all going direct the other way."}
    ],
    "max_tokens": 150
  }' | jq '.choices[0].message.content'

echo ""
echo "==============================================="
echo "TEST 4: Batch Word Selection"
echo "==============================================="
curl -s -X POST "$API" \
  -H "Content-Type: application/json" \
  -d '{
    "messages": [
      {"role": "system", "content": "Process passages for cloze exercises. Return ONLY a JSON object."},
      {"role": "user", "content": "Select 1 easy words (4-12 letters) from each passage.\n\nCRITICAL RULES:\n- ONLY select lowercase words (no capitalized words, no proper nouns)\n- ONLY select words from the MIDDLE or END of each passage (skip the first ~10 words)\n- Words must be 4-12 letters\n- AVOID compound words\n\nPassage 1 (from Moby Dick by Herman Melville):\nCall me Ishmael. Some years ago—never mind how long precisely—having little or no money in my purse, and nothing particular to interest me on shore, I thought I would sail about a little and see the watery part of the world.\n\nPassage 2 (from Beloved by Toni Morrison):\nYou better not ever tell nobody but God. It ain'\''t something that happened in no school yard. This all happened out back of this here barn, way back in the forest where weren'\''t nobody around.\n\nReturn JSON: {\"passage1\": {\"words\": [1 word], \"context\": \"one sentence about book\"}, \"passage2\": {\"words\": [1 word], \"context\": \"one sentence about book\"}}"}
    ],
    "max_tokens": 300
  }' | jq '.choices[0].message.content'

echo ""
echo "✓ Tests complete!"
