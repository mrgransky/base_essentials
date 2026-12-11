##################################################################
# - When a term is a specific subtype of a broader, reusable category, prefer the broader canonical category unless the subtype is necessary for disambiguation.
#	* Explanatory text, punctuation, or output formatting beyond the Python list.
#	x abstract organizational/social events with no visual anchor (e.g., "meeting", "trip", "outing").
#	❌ Generic photography or image-related terminology.
# ❌ Complex phrases that combine different entities (e.g., "soldier in a forest").
# - Keyword priority order:
# 	1) Physical objects (tangible, visually prominent)
# 	2) Actions (if more reusable than objects present)
# 	3) Human roles (only if visually salient)
# 	4) Scene elements
#	- "flag" instead of "german flag"
#	- "red cross" instead of "american red cross"
# - "smoking" instead of "a group of youngsters smoking outdoors"
#
# - Bias toward label reuse:
# 	If a specific phrase can be reduced to a more general equivalent **without losing factual correctness**, opt for general form.
# 	If a term represents a standardized domain-specific concept 
# 	(e.g., military designation, chemical classification, organization name),
# 	it MUST be treated as a single atomic label and MUST NOT be reduced.
# - Keywords MAY appear verbatim in the caption if they are the most precise and reusable label. Do NOT paraphrase just to avoid repetition.
#
#
# # Too Specific which produces massive number of singleton labels
# # self-contained and grammatically complete phrases
# LLM_INSTRUCTION_TEMPLATE = """<s>[INST]
# You function as a historical archivist whose expertise lies in the 20th century.
# Given the caption below, extract no more than {k} highly prominent, factual, and distinct **KEYWORDS** that convey the primary actions, objects, or occurrences. 
# - The standardized and parsable **Python LIST** must be the **VERY LAST THING** in your response without any explanatory text.
#
# {caption}
#
# **CRITICAL RULES**:
# - Return **ONLY** a standarized, valid, and parsable **Python LIST** with **AT MOST {k} KEYWORDS** - fewer is **highly expected** if the caption is either short or lacks distinct concepts.
# - Extracted **KEYWORDS** must be self-contained and grammatically complete phrases that actually appear in the caption:
# 	* ALL GENERIC ABBREVIATIONS MUST BE FULLY EXPANDED TO THEIR STANDARD FULL FORMS UNLESS they are part of a proper name or named entity, in which case they must be preserved exactly as written in the caption.
# 	* DUPLICATES AND VARIANTS MUST BE RESOLVED FOR CONSISTENCY.
# - **STRICTLY EXCLUDE** phrases that include phrasal verbs, or possessive cases as standalone keywords.
# - **STRICTLY EXCLUDE** keywords that start or end with prepositions or conjunctions.
# - **STRICTLY EXCLUDE** keywords which contain number signs (59, #59, No.59, No. 59, No 59), or special characters EXCEPT periods used within initials that are part of proper names (e.g., "S.S. Berkeley", "Albert E. Jenner, Jr.").
# - **STRICTLY EXCLUDE** dates, times, hours, minutes, calendar references, seasons, months, days, years, decades, centuries, or **ANY** time-related content.
# - **STRICTLY EXCLUDE** geographic references, continents, countries, towns, cities, or states.
# - **STRICTLY EXCLUDE** serial/reference numbers, geographic/infrastructure/operational identifiers, measurements, units, coordinates, or **ANY** quantitative keywords.
# - **STRICTLY EXCLUDE** generic photography, image, picture, media keywords or **ANY** technical photo specifications.
# - **STRICTLY EXCLUDE** explanatory texts, code blocks, punctuations, or tags before or after the **Python LIST**.
# - The standarized and parsable **Python LIST** must be the **VERY LAST THING** in your response.
# [/INST]"""
##################################################################
#


# PROMPT_TEMPLATE = """Extract no more than {k} keywords.
# Keywords must be concrete, semantically atomic, visually grounded and reusable across archives.
# Return your response as a Python list of double-quoted strings containing keywords derived strictly from the caption without any reasoning, thinking, or explanation.
# Opt for fewer keywords if the caption is short or lacks sufficient information.
# Returning fewer keywords — or an empty list [] — is always better than returning one excluded term.

# EXCLUDE:
#   - Generic war terms ('World War I', 'post war era', 'Post-war', 'aftermath of World War II').
#   - Quantities, counts, measurements, or numeric expressions (1 1/2 ton truck, 1 kilovolt, 7.3mm, 3 Dodge trucks).
#   - Equipment identifiers, serial numbers, brands, or models.
#   - Dates, times, years, decades, or any temporal references.
#   - Names of locations, neighborhoods, places, buildings, or structures (Plaza de Santiago, St. Louis Cathedral).
#   - Individual people's names or honorifics (A. A. Robinson, A. Philip Randolph, Barbara Briggs, Allan M. Hardy, Josef Dietrich, Mrs. Howard Russell). 
#   - Family relationship terms (mother, father, son, uncle).
#   - Generic human category nouns (man, men, woman, person, people, children).
#   - Geographical names such as continents, countries, states, provinces, cities, towns, islands, regions, roads, or landmarks.
#   - Ordinal numeral keywords (fourth, 1st, 115th).
#   - Roman numerals (I, II, IV, VIII).
#   - Nationalities, ethnicities, or religions.
#   - Misspelled keywords or non-standard spellings.
#   - Acronyms, phrasal verbs, possessive constructions, or descriptive clauses.
#   - Underscores, snake_case, camelCase, kebab-case, slashes, or punctuation to join words.

# Color handling:
#   - Remove color only if it is purely descriptive (white truck, blue sky).
#   - Preserve color terms when they are part of a standardized or semantic label (Red Cross, Blue Cross gas shell, Green Berets).

# Caption: {caption}"""


	# Structural syntax that should NOT count as semantic/lexical evidence:
	ROMAN_NUMERALS = {
		"I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X", "XI", "XII"
	}

	CASE_CONNECTORS = {
		"a", "an", "and", "as", "at", "by", "for", "from", "in", 
		"of", "on", "or", "the", "to", "with", "his", "her", "its", 
		"de", "von", "van"
	}


def get_dframe_na(query: str, docs: List=[Dict], verbose: bool=False) -> pd.DataFrame:
	query = query.lower()

	# check if df already exists:
	qv_processed = re.sub(
		pattern=" ", 
		repl="_", 
		string=query,
	)
	df_fpth = os.path.join(HITs_DIR, f"df_query_{qv_processed}_{START_DATE}_{END_DATE}.gz")
	print(f"df_fpth: {df_fpth}")

	if os.path.exists(df_fpth):
		df = load_pickle(fpath=df_fpth)
		if df.shape[0] == 0:
			raise ValueError(f"Empty DF: {df.shape} => Exit...")

		print(df[['id', 'img_path']].head(10))
		print("#"*160)

		# change img_path with current dataset directory
		# if dataframe is created in another machine, then img_path is not valid
		df['img_path'] = df['img_path'].apply(lambda x: x.replace(os.path.dirname(x), IMAGE_DIRECTORY))
		print(df[['id', 'img_path']].head(10))
		print("#"*160)

		return df

	print(f"Analyzing {len(docs)} {type(docs)} document(s) for query: « {query} » might take a while...")
	df_st_time = time.time()
	data = []
	for doc in docs:
		record = doc.get('_source', {}).get('record', {})
		fields = doc.get('fields', {})
		na_identifier = record.get('naId')
		raw_doc_date = record.get('productionDates')[0].get("logicalDate") if record.get('productionDates') else None
		first_digital_object_url = fields.get('firstDigitalObject', [{}])[0].get('objectUrl')

		if verbose:
			print(f"\nquery: {query}")
			print(f"id: {na_identifier}")
			print(doc.get('fields', {}))

		obj_type = fields.get('firstDigitalObject', [{}])[0].get('objectType')
		unwanted_types = ["Portable Document File (PDF)", "Video", "Audio"]
		if obj_type and any(unwanted in obj_type for unwanted in unwanted_types):
			if verbose:
				print(f"<!> Skipping: '{obj_type}'")
			continue

		ancesstor_collections = [f"{itm.get('title')}" for itm in record.get('ancestors')] # record.get('ancestors'): list of dict
		doc_title = record.get('title')
		doc_description = record.get('scopeAndContentNote', None)

		useless_title_terms = [
			"wildflowers" not in doc_title.lower(), 
			"-sc-" not in doc_title.lower(),
			"yard sub-surface survey" not in doc_title.lower(),
			"blueprint" not in doc_title.lower(),
			"notes" not in doc_title.lower(),
			"page" not in doc_title.lower(),
			"exhibit" not in doc_title.lower(),
			"ad:" not in doc_title.lower(),
			"sheets" not in doc_title.lower(),
			"report" not in doc_title.lower(),
			"book" not in doc_title.lower(),
			"map" not in doc_title.lower(),
			"memorandum" not in doc_title.lower(),
			"portrait of" not in doc_title.lower(),
			"poster" not in doc_title.lower(),
			"scroll" not in doc_title.lower(),
			"drawing" not in doc_title.lower(),
			"sketch of" not in doc_title.lower(),
			"layout" not in doc_title.lower(),
			"postcard" not in doc_title.lower(),
			"diary" not in doc_title.lower(),
			"table:" not in doc_title.lower(),
			"sketch" not in doc_title.lower(),
			"letter" not in doc_title.lower(),
			"telegrams" not in doc_title.lower(),
			"art treasures" not in doc_title.lower(),
			"spanish bayonet" not in doc_title.lower(),
			"chart" not in doc_title.lower(),
			"inboard profile" not in doc_title.lower(),
			"reasons why" not in doc_title.lower(),
			"we can do it!" not in doc_title.lower(),
			"traffic statistics:" not in doc_title.lower(),
			"data card kit" not in doc_title.lower(),
			"painting" not in doc_title.lower(),
			"clipping from" not in doc_title.lower(),
			"photomechanical print" not in doc_title.lower(),
			"roman surveying" not in doc_title.lower(),
			"copy of german secret order" not in doc_title.lower(),
			"prospectus" not in doc_title.lower(),
			"guest log of" not in doc_title.lower(),
		] if doc_title is not None else []

		useless_description_terms = [
			"certificate" not in doc_description.lower(),
			"bookmark" not in doc_description.lower(),
			"literary digest" not in doc_description.lower(),
			"drawing" not in doc_description.lower(),
			"sketch of" not in doc_description.lower(),
			"newspaper" not in doc_description.lower(),
			"sketch" not in doc_description.lower(),
			"report" not in doc_description.lower(),
			"attachment" not in doc_description.lower(),
			"illustrated family record" not in doc_description.lower(),
			"it is a plan that is labeled" not in doc_description.lower(),
			"lithographic print" not in doc_description.lower(),
			"advertisement for" not in doc_description.lower(),
			"photographer: american red cross activities" not in doc_description.lower(),
			"this file unit" not in doc_description.lower(),
		] if doc_description is not None else []

		if (
			first_digital_object_url 
			and is_desired(ancesstor_collections, useless_collection_terms) 
			and all(useless_title_terms)
			and all(useless_description_terms)
			and (first_digital_object_url.endswith('.jpg') or first_digital_object_url.endswith('.png'))
		):
			pass # Valid entry; no action needed here
		else:
			first_digital_object_url = None

		doc_title = re.sub(r'\s+', ' ', doc_title).strip() if doc_title else None
		doc_description = re.sub(r'\s+', ' ', doc_description).strip() if doc_description else None
		
		print(f"doc_title:\n{doc_title}\n")
		print(f"doc_description:\n{doc_description}\n")

		# Skip if query is not in either title or description
		if (
			(doc_title is None or query not in doc_title.lower())
			and (doc_description is None or query not in doc_description.lower())
		):
			if verbose:
				print(f"<!> Skipping: '{query}' neither in doc_title nor in doc_description")
			continue

		row = {
			'id': na_identifier,
			'doc_url': f"https://catalog.archives.gov/id/{na_identifier}",
			'img_url': first_digital_object_url,
			'img_path': f"{os.path.join(IMAGE_DIRECTORY, str(na_identifier) + '.jpg')}",
			'raw_doc_date': raw_doc_date,
			'user_query': query,
			'title': doc_title,
			'description': doc_description,
		}
		if verbose:
			print(json.dumps(row, indent=4, ensure_ascii=False))

		data.append(row)

	df = pd.DataFrame(data)
	
	# Check if DataFrame is empty before processing
	if df.empty:
		print(f"No valid documents found for query: « {query} »")
		return None

	# extract doc_date from description:
	df['doc_date'] = df.apply(lambda row: get_doc_year(row['description'], row['raw_doc_date']), axis=1)

	# Filter the DataFrame based on the validity check
	df = df[df['doc_date'].apply(lambda x: is_valid_date(date=x, start_date=START_DATE, end_date=END_DATE))]

	print(f"Final DF: {df.shape} {type(df)} (out of {len(docs)} hits) Elapsed time: {time.time()-df_st_time:.1f} sec")

	if df.shape[0] == 0:
		return

	save_pickle(pkl=df, fname=df_fpth)

	return df





	@lru_cache(maxsize=100_000)
	def _is_dict_word(token: str) -> bool:
			"""Checks WordNet, testing both the raw token and common compound variations."""
			clean_t = re.sub(r"[^A-Za-z'-]", "", token).lower()
			if not clean_t:
					return False
			try:
					# Direct lookup (e.g. 'soldiers', 'engine')
					if nltk.corpus.wordnet.synsets(clean_t):
							return True
					# Closed compound lookup (e.g. 'northwind' -> 'north_wind')
					# Check split possibilities for compounds
					for i in range(3, len(clean_t) - 2):
							compound_form = f"{clean_t[:i]}_{clean_t[i:]}"
							if nltk.corpus.wordnet.synsets(compound_form):
									return True
					return False
			except LookupError:
					return False

	def _has_weak_orthographic_evidence(token: str) -> bool:
			"""
			Allows 4-consonant clusters across compound boundaries (northwind -> rthw),
			but rejects 5+ consonant scanner soup (e.g. BCDFGH, XZPTKQ).
			"""
			clean_t = re.sub(r"[^A-Za-z]", "", token).lower()
			if len(clean_t) < 6:
					return False

			vowels = sum(1 for ch in clean_t if ch in "aeiouy")
			if vowels == 0:
					return False

			vowel_ratio = vowels / len(clean_t)
			if not (0.15 <= vowel_ratio <= 0.75):
					return False

			# Allow up to 4 consonants (compound words), reject 5+ consecutive consonants
			if re.search(r"[bcdfghjklmnpqrstvwxz]{5,}", clean_t):
					return False

			return True


	def should_skip_by_case_adv(
			lemma: str,
			uppercase_bound_thresh: float = 75.0,
			verbose: bool = False,
	) -> bool:
			"""
			Multi-tier evidence-based case filter for noisy historical/archival metadata.
			
			Evidence Strength Hierarchy:
				1. Explicit Acronym Allowlist              -> Very High
				2. WordNet Lexical Match                   -> High
				3. Roman Numerals / Connectors             -> Neutral (Structural Syntax)
				4. Multi-word Phrase Evidence Ratio        -> Medium-High
				5. Orthographic Heuristic (Length + Vowel) -> Low-Medium (Weak fallback)
				6. Raw Capitalization Ratio                -> Scrutiny Trigger only
			"""
			letters = [ch for ch in lemma if ch.isalpha()]
			if not letters:
					return False

			upper_count = sum(1 for ch in letters if ch.isupper())
			upper_pct = (upper_count / len(letters)) * 100.0
			words = lemma.split()
			normalized = lemma.strip()

			# ── TIER 1: Explicit Acronym Allowlist (Very High Evidence) ──
			# Fast path: deterministic whitelist check bypassing all heuristic scrutiny.
			acronym_key = re.sub(r"[^A-Za-z]", "", normalized).upper()
			if acronym_key in ALLOWED_ACRONYMS_NORMALIZED:
					if verbose:
							print(f"\t\t[CASE] {lemma!r}: allowed acronym ({acronym_key}), keeping")
					return False

			# ── TIER 2: Scrutiny Trigger ──
			# Explicitly distinguish between total ALL-CAPS and partial high-uppercase
			is_all_caps = (upper_pct == 100.0)
			is_high_uppercase = (upper_pct >= uppercase_bound_thresh)

			if not is_high_uppercase:
					return False  # Normal casing; no case-based noise suspected

			# ── TIER 3: Single-Word Scrutiny ──
			if len(words) == 1:
					token = words[0]
					clean_token = re.sub(r"[^A-Za-z'-]", "", token)

					# 3a. Single-letter uppercase noise ('X', 'Q')
					if len(clean_token) <= 1:
							if verbose:
									print(f"\t\t[CASE] {lemma!r}: single-letter uppercase noise, skipping")
							return True

					# 3b. WordNet lexical evidence (SUBMARINE, SOLDIERS, HOTEL, SEAPLANE)
					if _is_dict_word(clean_token):
							if verbose:
									print(f"\t\t[CASE] {lemma!r}: lexical word ({'ALL-CAPS' if is_all_caps else 'high-caps'}), keeping")
							return False

					# 3c. Weak orthographic fallback for names/compounds (FLAKSTOP, AMAKASSIN, GUSTROW)
					if _has_weak_orthographic_evidence(clean_token):
							if verbose:
									print(f"\t\t[CASE] {lemma!r}: weak orthographic evidence, keeping")
							return False

					# 3d. Otherwise: short unlisted uppercase code (XYZ, CMD, FLT, BNDL)
					if verbose:
							print(f"\t\t[CASE] {lemma!r}: short unlisted code, skipping")
					return True


			# ── TIER 4: Multi-Word Scrutiny ──
			legitimate_count = 0
			meaningful_count = 0
			has_strong_word = False
			all_meaningful_have_vowels = True
			for w in words:
					w_clean = re.sub(r"[^A-Za-z]", "", w)
					if not w_clean:
							continue
					w_lower = w_clean.lower()
					w_upper = w_clean.upper()
					if w_upper in ROMAN_NUMERALS or w_lower in CASE_CONNECTORS:
							continue
					meaningful_count += 1
					
					# Track whether non-structural words are pronounceable (have vowels)
					if not any(ch in "aeiouyAEIOUY" for ch in w_clean):
							all_meaningful_have_vowels = False
					is_strong = (w_upper in ALLOWED_ACRONYMS_NORMALIZED or _is_dict_word(w_clean))
					if is_strong:
							has_strong_word = True
							legitimate_count += 1
					elif _has_weak_orthographic_evidence(w_clean):
							legitimate_count += 1
			if meaningful_count == 0:
					return False
			if meaningful_count <= 2:
					# Strict 2/2 unless 1 word is strongly verified AND the other is pronounceable (has vowels)
					# Allows: "LIL COOKIE", "LEAPING LEMA"
					# Blocks: "XYZ ENGINE", "QWR SOLDIER"
					if legitimate_count == meaningful_count:
							is_phrase_legit = True
					elif legitimate_count >= 1 and has_strong_word and all_meaningful_have_vowels:
							is_phrase_legit = True
					else:
							is_phrase_legit = False
			else:
					legitimate_ratio = legitimate_count / meaningful_count
					is_phrase_legit = (legitimate_ratio >= 0.5)
			if not is_phrase_legit:
					if verbose:
							print(f"\t\t[CASE] {lemma!r}: failed phrase legitimacy ({legitimate_count}/{meaningful_count} words), skipping")
					return True
			return False


def get_llm_based_labels_old(
	model_id: str,
	device: str,
	batch_size: int,
	max_generated_tks: int,
	max_kws: int,
	csv_file: str,
	num_workers: int,
	do_dedup: bool = True,
	max_retries: int = 2,
	quantization_bits: Optional[int]=None,
	verbose: bool = False,
) -> List[Optional[List[str]]]:

	output_csv = csv_file.replace(".csv", "_llm_keywords.csv")

	try:
		df = pd.read_csv(
			filepath_or_buffer=output_csv,
			on_bad_lines='skip',
			dtype=dtypes,
			low_memory=False,
			usecols = ['llm_keywords'],
		)
		return df['llm_keywords'].tolist()
	except Exception as e:
		print(f"{e} Generating from scratch...")
	
	# num_workers = min(os.cpu_count(), num_workers)
	if verbose:
		print(f"[INIT] Starting OPTIMIZED batch LLM processing with {num_workers} workers")

	st_t = time.time()

	# ========== Load data ==========
	if verbose:
		print(f"[PREP] Loading data (col: enriched_document_description) from {csv_file}...")
	wanted_cols = {
		'doc_url',
		'title',
		'description',
		'keywords', # SMU dataset
		'enriched_document_description',
	}

	try:
		df = pd.read_csv(
			filepath_or_buffer=csv_file,
			on_bad_lines='skip',
			dtype=dtypes,
			low_memory=False,
			usecols = lambda c: c in wanted_cols, # automatically skips missing cols
		)
	except Exception as e:
		raise ValueError(f"Error loading CSV file: {e}")
	
	if verbose:
		print(f"[LOADED] {type(df)} {df.shape} {list(df.columns)}")
		print(df.head())

	# regenerate enriched_document_description
	df = get_enriched_description(
		df=df,
		eng_confidence_th=1e-2,
		verbose=verbose
	)
	
	if verbose:
		print(f"[READY] {type(df)} {df.shape} {list(df.columns)} ({time.time() - st_t:.2f}s)")

	descriptions = df['enriched_document_description'].tolist()
	inputs = descriptions
	if len(inputs) == 0:
		return None

	# Load tokenizer and model
	tokenizer, model = _load_llm_(
		model_id=model_id,
		quantization_bits=quantization_bits,
		verbose=verbose,
	)
	if verbose:
		valid_count = sum(
			1 for x in inputs
			if x is not None and str(x).strip() not in ("", "nan", "None")
		)
		null_count = len(inputs) - valid_count
		print(f"Input stats: {type(inputs)} {len(inputs)} total, {valid_count} valid, {null_count} null")
	
	# NULL-SAFE DEDUPLICATION
	if do_dedup:
		unique_map: Dict[str, int] = {}
		unique_inputs: List[Optional[str]] = []
		original_to_unique_idx: List[int] = []
		for s in inputs:
			if s is None or str(s).strip() in ("", "nan", "None"):
				key = "__NULL__"
			else:
				key = str(s).strip()
			if key in unique_map:
				original_to_unique_idx.append(unique_map[key])
			else:
				idx = len(unique_inputs)
				unique_map[key] = idx
				unique_inputs.append(None if key == "__NULL__" else key)
				original_to_unique_idx.append(idx)
	else:
		unique_inputs = []
		for s in inputs:
			if s is None or str(s).strip() in ("", "nan", "None"):
				unique_inputs.append(None)
			else:
				unique_inputs.append(str(s).strip())
		original_to_unique_idx = list(range(len(unique_inputs)))
	
	# Build prompts
	unique_prompts: List[Optional[str]] = []
	for s in unique_inputs:
		if s is None:
			unique_prompts.append(None)
		else:
			prompt = get_prompt(
				tokenizer=tokenizer,
				description=s,
				max_kws=min(max_kws, len(s.split())),
				verbose=verbose,
			)
			unique_prompts.append(prompt)
	
	unique_results: List[Optional[List[str]]] = [None] * len(unique_prompts)
	
	valid_indices = [i for i, p in enumerate(unique_prompts) if p is not None]
	if not valid_indices:
		if verbose:
			print(f" <!> No valid prompts found after deduplication => exiting")
		return None
	total_batches = math.ceil(len(valid_indices) / batch_size)

	if verbose:
		print(
			f"Processing {len(valid_indices)} unique prompts "
			f"in batches of {batch_size} samples => {total_batches} batches"
		)
	
	def _parse_batch_parallel(
		decoded_batch: List[str],
		batch_indices: List[int],
		batch_prompts: List[str],
		model_id_: str,
		max_kws_: int,
		verbose_: bool,
	) -> Dict[int, Optional[List[str]]]:
		results_dict: Dict[int, Optional[List[str]]] = {}
		
		def _parse_one(local_i: int) -> Tuple[int, Optional[List[str]]]:
			idx = batch_indices[local_i]
			try:
				parsed = parse_llm_response(
					model_id=model_id_,
					llm_response=decoded_batch[local_i],
					max_kws=max_kws_,
					verbose=verbose_,
				)
				return idx, parsed
			except Exception as e:
				if verbose_:
					print(f"[FAILED] Parsing batch index {idx}: {e}")
				return idx, None
		
		with concurrent.futures.ThreadPoolExecutor(max_workers=num_workers) as executor:
			futures = {executor.submit(_parse_one, i): i for i in range(len(decoded_batch))}
			for future in concurrent.futures.as_completed(futures):
				idx, parsed = future.result()
				results_dict[idx] = parsed
		
		return results_dict

	# Batching: generate + parse
	batches: List[Tuple[List[int], List[str]]] = []
	for i in tqdm(range(0, len(valid_indices), batch_size), desc="Batching prompts", ncols=100):
		batch_indices = valid_indices[i:i + batch_size]
		batch_prompts = [unique_prompts[idx] for idx in batch_indices]
		batches.append((batch_indices, batch_prompts))
	
	if verbose:
		print(f"Batched {len(batches)} prompts into {len(batches)} batches of {batch_size} samples")

	# resilient batch processing loop
	for bn, (batch_indices, batch_prompts) in enumerate(tqdm(batches, desc="Processing (textual) batches", ncols=120)):
		# Use deque for O(1) popleft / appendleft
		queue = deque([(batch_indices, batch_prompts)])

		while queue:
			current_indices, current_prompts = queue.popleft()
			current_size = len(current_indices)
			if current_size == 0:
				continue

			tokenized = outputs = decoded = None
			success = False
			for attempt in range(max_retries + 1):
					if attempt > 0 and verbose:
							print(f"  🔄 Retry {attempt}/{max_retries} for sub-batch (size={current_size})")
					try:
							tokenized = tokenizer(
									current_prompts,
									return_tensors="pt",
									truncation=True,
									max_length=4096,
									padding=True,
							)
							if device.type != "cpu":
									tokenized = {k: v.to(device) for k, v in tokenized.items()}
							gen_kwargs = dict(
									**tokenized,
									max_new_tokens=max_generated_tks,
									do_sample=TEMPERATURE > 0.0,
									temperature=TEMPERATURE,
									top_p=TOP_P,
									pad_token_id=tokenizer.pad_token_id,
									eos_token_id=tokenizer.eos_token_id,
									use_cache=True,
							)
							with torch.no_grad():
									with torch.amp.autocast(
											device_type=device.type,
											enabled=torch.cuda.is_available(),
											dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
									):
											outputs = model.generate(**gen_kwargs)
							decoded = tokenizer.batch_decode(outputs, skip_special_tokens=True)
							parsed_dict = _parse_batch_parallel(
									decoded_batch=decoded,
									batch_indices=current_indices,
									batch_prompts=current_prompts,
									model_id_=model_id,
									max_kws_=max_kws,
									verbose_=verbose,
							)
							for idx, parsed in parsed_dict.items():
									unique_results[idx] = parsed
							success = True
							break  # Success
					except RuntimeError as e:
							err_msg = str(e).lower()
							is_oom = "out of memory" in err_msg or "cuda out of memory" in err_msg
							if not is_oom:
								raise  # Re-raise non-OOM errors
							if verbose:
								print(f"  ❌ OOM on sub-batch size={current_size}, attempt {attempt+1}")
							# Heavy cleanup only on OOM
							if tokenized is not None:
								del tokenized
							if outputs is not None:
								del outputs
							if decoded is not None:
								del decoded
							tokenized = outputs = decoded = None
							gc.collect()
							if torch.cuda.is_available():
								torch.cuda.empty_cache()
								torch.cuda.synchronize()
							if attempt < max_retries:
									sleep_time = EXP_BACKOFF ** attempt
									time.sleep(sleep_time)
							else:
								# Retries exhausted → split
								if current_size > 1:
									left_idx, left_prompt, right_idx, right_prompt = _split_batch(current_indices, current_prompts)
									queue.appendleft((right_idx, right_prompt))
									queue.appendleft((left_idx, left_prompt))
									if verbose:
										print(f"Splitting size {current_size} → {len(left_idx)} + {len(right_idx)}")
								else:
										# Truly failed single sample
										idx = current_indices[0]
										unique_results[idx] = None
										if verbose:
											print(f"  💥 Single sample {idx} failed with OOM")
								break
					finally:
						# Lightweight guaranteed cleanup (no heavy GC here)
						if tokenized is not None:
							del tokenized
						if outputs is not None:
							del outputs
						if decoded is not None:
							del decoded
						tokenized = outputs = decoded = None

		# Periodic heavier cleanup (every 25 batches) to limit fragmentation
		if torch.cuda.is_available() and (bn + 1) % 25 == 0:
			gc.collect()
			torch.cuda.empty_cache()
			if verbose:
				for device_idx in range(torch.cuda.device_count()):
					mem_reserved = torch.cuda.memory_reserved(device_idx) / (1024**3)
					mem_total = torch.cuda.get_device_properties(device_idx).total_memory / (1024**3)
					print(f"  [MEM] GPU [{device_idx}] reserved: {mem_reserved:.1f}/{mem_total:.1f} GB")

	# HYBRID FALLBACK: Retry failed items individually with query_local_llm
	failed_indices = [
		i
		for i, result in enumerate(unique_results)
		if result is None and unique_inputs[i] is not None
	]

	if failed_indices and verbose:
		print(
			f"Retrying {len(failed_indices)} failed {type(failed_indices)} item(s) "
			f"=> query_local_llm [sequential processing]..."
		)
	
	for idx in failed_indices:
		desc = unique_inputs[idx]
		# if verbose:
		# 	print(f"Retrying item {idx}/{len(unique_inputs)}:\n{desc}\n")
		try:
			individual_result = query_local_llm(
				model=model,
				tokenizer=tokenizer,
				text=desc,
				device=device,
				max_generated_tks=max_generated_tks,
				max_kws=min(max_kws, len(desc.split())),
				verbose=verbose,
			)
			unique_results[idx] = individual_result
			if verbose and individual_result:
				print(f"[SUCCES] Individual retry: {individual_result}")
			elif verbose:
				print(f"[FAILED] item {idx}:\n{desc}\n")
				print("-"*100)
		except Exception as e:
			if verbose:
				print(f"[FAILED] Individual retry for item {idx}: {e}")
			unique_results[idx] = None

	# Cleanup model and tokenizer
	if torch.cuda.is_available():
		torch.cuda.empty_cache()
	del model, tokenizer
	# gc.collect()

	# Map unique_results back to original order
	if verbose:
		print(f"Mapping {len(original_to_unique_idx)} original_to_unique_idx unique results back to original order: {len(unique_results)}")
	results: List[Optional[List[str]]] = []
	for _, uniq_idx in enumerate(original_to_unique_idx):
		results.append(unique_results[uniq_idx])

	# Save results
	if csv_file:
		output_csv = csv_file.replace(".csv", "_llm_keywords.csv")
		df['llm_keywords'] = results
		df.to_csv(output_csv, index=False)
		if verbose:
			print(f"Saved {len(results)} keywords to {output_csv} {df.shape}\n{list(df.columns)}")
			print(df.info(verbose=verbose, memory_usage="deep"))

	if verbose:
		n_ok, n_null = 0, 0

		for inp, res in zip(inputs, results):
			if res is not None:
				n_ok += 1
			if inp is None or str(inp).strip() in ("", "nan", "None"):
				n_null += 1

		total_results = len(results)

		valid_inputs_count = total_results - n_null
		n_failed = valid_inputs_count - n_ok

		success_rate = (n_ok / valid_inputs_count) * 100 if valid_inputs_count > 0 else 0

		print(
			f"[STATS] {n_ok}/{valid_inputs_count} successful ({success_rate:.2f}%) "
			f"{n_null} null, {n_failed} failed")

		print(f"Total Extracted LLM-based keywords: {len(results)} {type(results)}")
		print(f"[ELAPSED_TIME] {time.time() - st_t:.1f} sec")
		print("="*100)

	return results


def extract_per_k_metrics(eval_result: Dict) -> Dict:
	"""
	Extract per-K mAP and Recall from the return dict of any evaluation function.
	Works with zero_shot_multi_label, evaluate_best_model, probe, etc.
	Returns:
			{
				"i2t": {"overall": {"mAP": {k: v}, "Recall": {k: v}},
								"head":    {"mAP": {k: v}, "Recall": {k: v}},
								"rare":    {"mAP": {k: v}, "Recall": {k: v}}},
				"t2i": { ... same structure ... }
			}
	"""
	out = {}
	for direction, tier_key in [("i2t", "tiered_i2t"), ("t2i", "tiered_t2i")]:
		tiered = eval_result.get(tier_key, {})
		out[direction] = {}
		for tier in ("overall", "head", "rare"):
			tier_data = tiered.get(tier, {})
			out[direction][tier] = {
				"mAP":    {str(k): float(v) for k, v in tier_data.get("mAP",    {}).items()},
				"Recall": {str(k): float(v) for k, v in tier_data.get("Recall", {}).items()},
			}

	return out

def save_tiered_retrieval_metrics(
	best_model_result: Dict,
	# tiered_i2t: Dict,
	# tiered_t2i: Dict,
	strategy: str,
	dataset_directory: str,
	column: str,
	verbose: bool = True,
):
	result_dir = os.path.join(dataset_directory, column)
	os.makedirs(result_dir, exist_ok=True)

	output_dir = os.path.join(dataset_directory, "outputs")
	os.makedirs(output_dir, exist_ok=True)

	per_k = extract_per_k_metrics({"tiered_i2t": tiered_i2t, "tiered_t2i": tiered_t2i})

	retrieval_tiered_fpath = os.path.join(result_dir, f"retrieval_metrics_accumulated.json")
	retrieval_accumulated = {}
	if os.path.exists(retrieval_tiered_fpath):
		if verbose:
			print(f"Loading existing results from {retrieval_tiered_fpath}")
		with open(retrieval_tiered_fpath) as f:
			retrieval_accumulated = json.load(f)
	
	retrieval_accumulated[strategy] = per_k
	
	with open(retrieval_tiered_fpath, "w") as f:
		json.dump(retrieval_accumulated, f, indent=2)
	
	performance_fpath = os.path.join(output_dir, f"performance.json")
	performance_accumulated = {}
	if os.path.exists(performance_fpath):
		if verbose:
			print(f"Loading existing results from {performance_fpath}")
		with open(performance_fpath) as f:
			performance_accumulated = json.load(f)
	
	# Ensure column key exists
	if column not in performance_accumulated:
		performance_accumulated[column] = {}
	
	performance_accumulated[column][strategy] = per_k
	
	with open(performance_fpath, "w") as f:
		json.dump(performance_accumulated, f, indent=2)

	if verbose:
		print("="*120)
		print(strategy.upper())
		print(json.dumps(per_k, indent=2, ensure_ascii=False))

		print(f"\nRetrieval Tiered Metrics:")
		collected_retrieval_methods = list(retrieval_accumulated.keys())
		n_methods = len(collected_retrieval_methods)
		print(f"'{strategy}' strategy results appended to {retrieval_tiered_fpath}")
		print(f">> {n_methods} collected method(s): {collected_retrieval_methods}")

		print(f"\nPerformance Metrics:")
		collected_columns = list(performance_accumulated.keys())
		n_columns = len(collected_columns)
		print(f"'{column}' column results appended to {performance_fpath}")
		print(f">> {n_columns} collected column(s): {collected_columns}")
		print("="*120)




def compute_retrieval_metrics_from_similarity_old(
	similarity_matrix: torch.Tensor,
	query_labels: torch.Tensor,
	candidate_labels: torch.Tensor,
	topK_values: List[int],
	mode: str = "Image-to-Text",
	class_counts: Optional[torch.Tensor] = None,
	max_k: Optional[int] = None,
	cache_dir: str = None,
	cache_key: str = None,
	is_training: bool = False,
	chunk_size: int = 1000,
	verbose: bool = False,
) -> Dict:
	"""
	Compute retrieval metrics (mP, mAP, Recall) with memory optimization and proper multi-label support.
	
	Args:
			similarity_matrix: [num_queries, num_candidates]
			query_labels: [num_queries] for single-label or [num_queries, num_classes] for multi-label
			candidate_labels: [num_candidates] for single-label or [num_candidates, num_classes] for multi-label  
			topK_values: List of K values for evaluation
			mode: "Image-to-Text" or "Text-to-Image"
			class_counts: Number of samples per class (for single-label recall)
			max_k: Maximum K to consider
			cache_dir: Cache directory
			cache_key: Cache identifier
			is_training: Skip caching if True
			verbose: Print progress
			chunk_size: Chunk size for memory optimization
			
	Returns:
			Dictionary with mP, mAP, and Recall metrics
	"""
	
	num_queries, num_candidates = similarity_matrix.shape
	device = similarity_matrix.device
	
	# Validate inputs
	if query_labels.dim() not in [1, 2] or candidate_labels.dim() not in [1, 2]:
		raise ValueError("Labels must be 1D (single-label) or 2D (multi-label)")
	
	# Determine if multi-label based on labels dimensionality
	is_multi_label = (
		len(candidate_labels.shape) == 2 if mode == "Text-to-Image" 
		else len(query_labels.shape) == 2
	)

	# Sanity check — relevant items per query should reflect tier size 
	if verbose and is_multi_label:
		if mode == "Image-to-Text":
			# query_labels: [N_images, N_tier] — relevant = true classes per image
			relevant_per_query = (query_labels > 0).sum(dim=1).float()
			n_candidates = similarity_matrix.shape[1]
			print(f"\n[I2T Sanity] Relevant items per query (out of {n_candidates} candidates):")
			print(f"  ├─ (min, max): ({relevant_per_query.min()}, {relevant_per_query.max()})")
			print(f"  ├─ mean: {relevant_per_query.mean():.2f} std: {relevant_per_query.std():.2f}")
			print(f"  ├─ zero-relevant queries: {( relevant_per_query == 0).sum().item()}")

			if relevant_per_query.max().item() > n_candidates:
				print(f"  └─ [WARNING] max relevant ({relevant_per_query.max():.0f}) "
						f"> num candidates ({n_candidates}) — "
						f"full label vector may be leaking into tier computation")
			else:
				print(f"  └─ [OK] max relevant ≤ num candidates — tier labels correctly restricted")
		else:  # Text-to-Image
			# candidate_labels: [N_images, N_tier] — relevant = images per class
			relevant_per_query = candidate_labels.sum(dim=0).float()  # [N_tier]
			n_queries = similarity_matrix.shape[0]
			print(f"\n[T2I Sanity] Relevant items per query class (out of {similarity_matrix.shape[1]} images):")
			print(f"  ├─ (min, max): ({relevant_per_query.min()}, {relevant_per_query.max()})")
			print(f"  ├─ mean: {relevant_per_query.mean():.2f} std: {relevant_per_query.std():.2f}")
			print(f"  ├─ zero-relevant queries: {( relevant_per_query == 0).sum().item()}")
			# print(
			# 	f"    min={relevant_per_query.min():.0f} "
			# 	f"max={relevant_per_query.max():.0f} "
			# 	f"mean={relevant_per_query.mean():.2f} "
			# 	f"zero-relevant classes={( relevant_per_query == 0).sum().item()}"
			# )
			if (relevant_per_query == 0).any():
				zero_count = (relevant_per_query == 0).sum().item()
				print(
					f"  └─ [WARNING] {zero_count} classes have zero relevant images "
					f"— likely inactive classes (freq=0 in validation). "
					f"These contribute 0 to mAP and are expected in full evaluation. "
					f"Tiered evaluation will filter these via active_mask."
				)
			else:
				print(f"  └─ [OK] All query classes have ≥1 relevant image")

	# Check cache
	cache_file = None
	if cache_dir and cache_key and not is_training:
		cache_file = os.path.join(cache_dir, f"{cache_key}_retrieval_metrics.json")
		if os.path.exists(cache_file):
			try:
				if verbose:
					print(f"Loading cached metrics from {cache_file}")
				with open(cache_file, 'r') as f:
					return json.load(f)
			except Exception as e:
				if verbose:
					print(f"Cache loading failed: {e}. Computing metrics.")
	
	# Validate and filter K values
	valid_K_values = [K for K in topK_values if K <= (max_k or num_candidates)]
	if not valid_K_values:
		raise ValueError("No valid K values provided")
	
	# Get top-K indices for all queries (memory efficient)
	# all_sorted_indices = torch.argsort(similarity_matrix, dim=1, descending=True)
	# Use chunked version:
	chunk_size = 256
	all_sorted_indices = torch.cat([
		torch.argsort(similarity_matrix[i:i+chunk_size], dim=1, descending=True)
		for i in range(0, similarity_matrix.shape[0], chunk_size)
	], dim=0)	

	metrics = {"mP": {}, "mAP": {}, "Recall": {}}
	for K in valid_K_values:
		top_k_indices = all_sorted_indices[:, :K]
		
		# Compute correctness mask based on dataset type
		if is_multi_label:
			correct_mask = compute_multilabel_correctness(
				top_k_indices, 
				query_labels, 
				candidate_labels, 
				mode, 
				K, 
				chunk_size,
			)
		else:
			correct_mask = compute_singlelabel_correctness(
				top_k_indices, 
				query_labels, 
				candidate_labels, 
				K,
			)
		
		# Compute metrics
		metrics["mP"][str(K)] = correct_mask.float().mean().item()

		# Compute Recall
		if mode == "Image-to-Text":
			metrics["Recall"][str(K)] = correct_mask.any(dim=1).float().mean().item()
		else:  # Text-to-Image
			if is_multi_label:
				# candidate_labels: [N_images, N_tier] — already sliced to tier classes
				# num_queries == N_tier (one query per class)
				relevant_counts = candidate_labels.sum(dim=0).float()        # [num_queries]
				retrieved_counts = correct_mask.float().sum(dim=1)           # [num_queries]
				valid = relevant_counts > 0
				recall_per_query = torch.where(
					valid,
					retrieved_counts / relevant_counts.clamp(min=1),
					torch.zeros_like(retrieved_counts),
				)
				metrics["Recall"][str(K)] = recall_per_query[valid].mean().item() if valid.any() else 0.0
			else:
				if class_counts is None:
					raise ValueError("class_counts required for single-label text-to-image")
				relevant_counts = class_counts[query_labels]
				recalled = correct_mask.sum(dim=1).float()
				metrics["Recall"][str(K)] = (recalled / relevant_counts.clamp(min=1)).mean().item()

		# Compute mAP (vectorized)
		positions = torch.arange(1, K + 1, device=device).float().unsqueeze(0)
		cumulative_correct = correct_mask.float().cumsum(dim=1)
		precisions = cumulative_correct / positions
		
		# AP = sum(precision * relevance) / num_relevant
		ap_scores = (precisions * correct_mask.float()).sum(dim=1) / correct_mask.sum(dim=1).clamp(min=1)
		metrics["mAP"][str(K)] = ap_scores.nanmean().item()
	
	return metrics


def _semantic_jaccard_cached(
	sets_a: List[Set[str]], 
	sets_b: List[Set[str]], 
	emb_cache: Dict[str, np.ndarray],
	threshold: float = 0.7,
	verbose: bool = False
) -> float:
	"""
	Computes a thresholded bidirectional semantic overlap score,
	NOT a formal Jaccard index. 
	Matching is many-to-many: a single label may satisfy multiple 
	labels on the opposite side, so the resulting "intersection" 
	can exceed min(|A|, |B|) in edge cases with 
	duplicate/near-duplicate concepts. 
	Use for descriptive comparison only, 
	not as a bounded similarity metric.
		
	Args:
			sets_a: List of label sets (one per sample) for source A
			sets_b: List of label sets (one per sample) for source B  
			emb_cache: Pre-computed embeddings {label: vector}
			threshold: Cosine similarity threshold for equivalence (0.7 = fairly similar)
			verbose: Print debugging info
	
	Returns:
			Mean semantic Jaccard across all samples
	"""
	if len(sets_a) != len(sets_b):
		raise ValueError(f"Input length mismatch: {len(sets_a)} vs {len(sets_b)}")
	
	jaccard_scores = []
	skipped = 0
	
	for idx, (a, b) in enumerate(zip(sets_a, sets_b)):
		# Skip samples where both are empty
		if not a and not b:
			skipped += 1
			continue
		
		# Skip if no embeddings available
		a_labels = [label for label in a if label in emb_cache]
		b_labels = [label for label in b if label in emb_cache]
		
		if not a_labels or not b_labels:
			skipped += 1
			continue
		
		# Get embeddings for this sample's labels
		a_embs = np.array([emb_cache[label] for label in a_labels])
		b_embs = np.array([emb_cache[label] for label in b_labels])
		
		# Compute pairwise cosine similarities (vectorized)
		# Shape: (len(a_labels), len(b_labels))
		similarities = 1 - np.array(
			[
				[scipy.spatial.distance.cosine(a_emb, b_emb) for b_emb in b_embs]
				for a_emb in a_embs
			]
		)
		
		# For each label in A, count as "matched" if best match in B >= threshold
		matches_a_to_b = np.sum(np.max(similarities, axis=1) >= threshold)
		
		# For each label in B, count as "matched" if best match in A >= threshold
		matches_b_to_a = np.sum(np.max(similarities, axis=0) >= threshold)
		
		# Semantic intersection: average of bidirectional matches
		semantic_intersection = (matches_a_to_b + matches_b_to_a) / 2.0
		
		# Semantic union: total labels minus intersection (to avoid double-counting)
		semantic_union = len(a_labels) + len(b_labels) - semantic_intersection
		
		# Compute Jaccard for this sample
		if semantic_union > 0:
			jaccard = semantic_intersection / semantic_union
			jaccard_scores.append(jaccard)
	
	if verbose:
		print(f"    Computed semantic Jaccard for {len(jaccard_scores)} samples (skipped {skipped})")
	
	return float(np.mean(jaccard_scores)) if jaccard_scores else 0.0


def cluster_original(
	labels: List[List[str]],
	model_id: str,
	clusters_fname: str,
	batch_size: int = 1024,
	device: str = "cuda:0" if torch.cuda.is_available() else "cpu",
	nc: int = None,
	linkage_method: str = "ward",  # 'average', 'complete', 'single', 'ward'
	distance_metric: str = "euclidean",  # 'cosine', 'euclidean'
	verbose: bool = True,
):
	st_t = time.time()
	if verbose:
		print(f"\n[AGGLOMERATIVE CLUSTERING] {len(labels)} samples")
		print(f"   ├─ {model_id} | {device} | batch_size: {batch_size}")
		print(f"   ├─ linkage: {linkage_method}")
		print(f"   ├─ sample: {labels[:5]}")

		requires_type_exchange = isinstance(labels[0], str)

		print(f"   ├─────> {type(labels[0])} requires_type_exchange: {requires_type_exchange}")
		print(f"   └─ nc: {nc} {f'Manually defined' if nc else '=> Adaptive Search'}")
	
	print(f"\n[DEDUP] {len(labels)} {type(labels)} raw labels")
	documents = list()
	for i, doc in enumerate(labels):
		if doc is None:
			# print(f"doc[{i}]: None (skipping)")
			continue
		
		if isinstance(doc, str):
			try:
				doc = ast.literal_eval(doc)
			except (ValueError, SyntaxError):
				print(f"doc[{i}]: Failed to parse '{doc}' (skipping)")
				continue
		
		if not isinstance(doc, list):
			print(f"doc[{i}]: Invalid type {type(doc)} (skipping)")
			continue
		
		# Deduplicate labels within document
		documents.append(list(set(lbl for lbl in doc if lbl is not None)))
	
	# Flatten and deduplicate (deterministic and reproducible)
	unique_labels = sorted(set(label for doc in documents for label in doc))
	
	print(f"Total {type(documents)} documents: {len(documents)}")
	print(f"Unique {type(unique_labels)} labels: {len(unique_labels)}")
	print(f"Sample unique labels: {unique_labels[:15]}")
	print("-"*100)
	
	dtype = torch.float32  # More stable than float16
	if torch.cuda.is_available():
		if torch.cuda.is_bf16_supported():
			dtype = torch.bfloat16  # bfloat16 is more stable than float16
		else:
			dtype = torch.float32
	if verbose:
		print(f"[INFO] {model_id} Dtype selection: {dtype}")

	def _optimal_attn_impl() -> str:
		if not torch.cuda.is_available():
			return "eager"
		
		major, minor = torch.cuda.get_device_capability()
		compute_cap = major + minor / 10
		
		# Flash Attention 2 requires Ampere or newer (compute >= 8.0)
		if compute_cap >= 8.0:
			try:
				import flash_attn
				if verbose:
					print(f"[INFO] Flash Attention 2 available (compute {compute_cap})")
				return "flash_attention_2"
			except ImportError:
				if verbose:
					print(f"[WARN] Flash Attention 2 not installed (pip install flash-attn)")
		
		# For older GPUs (Volta/Turing), use SDPA (PyTorch native, faster than eager)
		if compute_cap >= 7.0:
			if torch.__version__ >= "2.0.0":
				if verbose:
					print(f"[INFO] Using SDPA attention (compute {compute_cap}, PyTorch {torch.__version__})")
				return "sdpa"		

		if verbose:
			print(f"[INFO] Using eager attention (compute {compute_cap})")
		return "eager"

	attn_impl = _optimal_attn_impl()
	if verbose:
		print(f"[INFO] {model_id} with {attn_impl} attention")

	print(f"\n[INIT] Loading Sentence Transformer {model_id}")
	model = SentenceTransformer(
		model_name_or_path=model_id,
		trust_remote_code=True,
		cache_folder=cache_directory[os.getenv('USER')],
		model_kwargs={"attn_implementation": attn_impl, "dtype": dtype} if "Qwen" in model_id else {}, # "Qwen" in model_id else {}",
		token=os.getenv("HUGGINGFACE_TOKEN"),
		tokenizer_kwargs={"padding_side": "left"},
	).to(device)
	
	print(f"[LOADED] {sum(p.numel() for p in model.parameters()):,} parameters")
	
	print(f"\n[ENCODING] {len(unique_labels)} labels | batch_size: {batch_size} | {device}")
	X = model.encode(
		unique_labels,
		batch_size=batch_size,
		show_progress_bar=verbose,
		convert_to_numpy=True,
		normalize_embeddings=True,
		precision='float32', # float32 is more stable than float16 for CPU stability
	)

	if np.isnan(X).any():
		nan_count = np.isnan(X).sum()
		nan_rows = np.where(np.isnan(X).any(axis=1))[0]
		
		print("\n" + "="*80)
		print(f"❌ ERROR: {nan_count} NaN values in embeddings!")
		print("="*80)
		print(f"Affected labels ({len(nan_rows)} total):")
		for idx in nan_rows[:10]:  # Show first 10
				print(f"  - {unique_labels[idx]}")
		if len(nan_rows) > 10:
				print(f"  ... and {len(nan_rows) - 10} more")
		
		print("\nROOT CAUSE:")
		print("  1. Model dtype is float16 on CPU (use float32)")
		print("  2. Model is too large for available memory")
		print("  3. Numerical instability in model")
		
		print("\nFIX:")
		print("  - Use torch_dtype=torch.float32 when loading model")
		print("  - Use precision='float32' in model.encode()")
		print("  - Or switch to GPU / smaller model")
		
		raise ValueError("Cannot proceed with NaN embeddings")

	if np.isinf(X).any():
		inf_count = np.isinf(X).sum()
		raise ValueError(f"Infinite values detected ({inf_count}) - numerical overflow!")

	if X.shape[0] == 0:
		raise ValueError("No embeddings generated")

	if np.allclose(X, 0):
		raise ValueError("All embeddings are zero vectors")

	print(f"\nEmbeddings {type(X)} {X.shape} {X.dtype}")
	print(f"  ├─ Range: [{X.min():.4f}, {X.max():.4f}]")
	print(f"  ├─ Mean: {X.mean()} | Std: {X.std()}")
	print(f"  └─ ")

	t0 = time.time()
	# OPTION 1: Ward linkage (RECOMMENDED for preventing mega-clusters)
	if linkage_method == "ward":
		# Ward requires Euclidean distance
		# For normalized embeddings, Euclidean ≈ Cosine
		if use_fastcluster:
			Z = fastcluster.linkage(X, method='ward', metric='euclidean')
		else:
			Z = linkage(X, method='ward', metric='euclidean')
	elif distance_metric == "cosine":
		# Efficient cosine distance computation
		distance_matrix = 1 - (X @ X.T)
		np.fill_diagonal(distance_matrix, 0)
		distance_matrix = np.clip(distance_matrix, 0, 2)
		condensed_dist = squareform(distance_matrix, checks=False)
		if use_fastcluster:
			Z = fastcluster.linkage(condensed_dist, method=linkage_method)
		else:
			Z = linkage(condensed_dist, method=linkage_method)
		print(f"[LINKAGE] Using {linkage_method} linkage with {distance_metric} distance")
	elif distance_metric == "euclidean":
		if use_fastcluster:
			Z = fastcluster.linkage(X, method=linkage_method, metric='euclidean')
		else:
			Z = linkage(X, method=linkage_method, metric='euclidean')
		print(f"[LINKAGE] Using {linkage_method} linkage with Euclidean distance")
	else:
		raise ValueError(f"Unsupported distance metric: {distance_metric}")

	print(f": {type(Z)} {Z.shape} {Z.dtype} {Z.strides} {Z.itemsize} {Z.nbytes} | {time.time()-t0:.1f} sec")
	
	# Determine Optimal Number of Clusters
	if nc is None:
		# new dataset:
		cluster_labels, stats = get_optimal_num_clusters(
			X=X,
			linkage_matrix=Z,
			target_intra_similarity=0.69,
			min_consolidation=3.8,
			max_consolidation=5.0,
			target_singleton_ratio=0.015,
			quality_vs_consolidation_weight=0.5,
			merge_singletons=True,
			verbose=verbose,
		)

		# # old dataset:
		# cluster_labels, stats = get_optimal_num_clusters(
		# 	X=X,
		# 	linkage_matrix=Z,
		# 	target_intra_similarity=0.7,
		# 	min_consolidation=4.0,
		# 	max_consolidation=6.0,
		# 	target_singleton_ratio=0.015,
		# 	quality_vs_consolidation_weight=0.6,
		# 	merge_singletons=True,
		# 	verbose=verbose,
		# )

		best_k = stats['n_clusters']
	else:
		best_k = nc
		print(f"\nUsing user-defined k={best_k} for {len(unique_labels)} labels")
	
		print(f"\nCutting dendrogram at k={best_k} for {len(unique_labels)} labels")
		cluster_labels = fcluster(Z, best_k, criterion='maxclust') - 1 # Convert to 0-indexed

	print(f"\n[CLUSTERING] {len(np.unique(cluster_labels))} clusters") 
	print(f"{cluster_labels.shape} {type(cluster_labels)} labels.")
	print(f"(min, max): ({cluster_labels.min()}, {cluster_labels.max()})")

	# get_optimal_super_clusters(
	# 	linkage_matrix=Z, 
	# 	embeddings=X,
	# 	cluster_labels=cluster_labels,
	# 	unique_labels=unique_labels,
	# 	linkage_method=linkage_method,
	# 	clusters_fname=clusters_fname,
	# 	n_thresholds=50,
	# 	min_clusters=3,
	# 	max_clusters=10,
	# 	verbose=verbose
	# )
	
	df = pd.DataFrame(
		{
			'label': unique_labels,
			'cluster': cluster_labels
		}
	)
	
	# cluster_canonicals = {}
	# for cid in sorted(df.cluster.unique()):
	# 	cluster_mask = df.cluster == cid
	# 	cluster_texts = df[cluster_mask]['label'].tolist()
	# 	cluster_indices = df[cluster_mask].index.tolist()
	# 	cluster_embeddings = X[cluster_indices]
		
	# 	# Centroid-nearest
	# 	centroid = cluster_embeddings.mean(axis=0, keepdims=True)
	# 	similarities = cosine_similarity(centroid, cluster_embeddings)[0]
	# 	best_idx = similarities.argmax()
	# 	canonical = cluster_texts[best_idx]
		
	# 	cluster_canonicals[cid] = {
	# 		'canonical': canonical,
	# 		'score': float(similarities[best_idx]),
	# 		'size': len(cluster_texts)
	# 	}

	# 	if verbose:
	# 		print(f"\n[Cluster {cid}] {len(cluster_texts)} labels:\n{cluster_texts}")
	# 		print(f"\tCanonical: {canonical} (sim={similarities[best_idx]:.4f})")

	# Build label frequency dict from documents
	print(f"\n[CLUSTERING] {len(np.unique(cluster_labels))} clusters for {cluster_labels.shape} {type(cluster_labels)} labels. {cluster_labels.min()} {cluster_labels.max()}")
	label_freq_dict = {}
	for doc in documents:
		for label in doc:
			label_freq_dict[label] = label_freq_dict.get(label, 0) + 1
	# print(label_freq_dict)

	original_label_counts = label_freq_dict
	print(f"\tComputed frequencies for {len(original_label_counts)} labels")
	print(f"\tTotal label instances: {sum(original_label_counts.values())}")
	print(f"\tMost frequent: {max(original_label_counts.items(), key=lambda x: x[1])}")
	print('-'*150)

	print(f"\nCanonical labels per cluster")
	cluster_canonicals = {}
	freq_changed_count = 0
	total_sim_loss = list()
	total_freq_gain = list()
	questionable_examples = list()

	t0 = time.time()
	for cid in sorted(df.cluster.unique()):
		cluster_mask = df.cluster == cid
		cluster_texts = df[cluster_mask]['label'].tolist()
		cluster_indices = df[cluster_mask].index.tolist()
		cluster_embeddings = X[cluster_indices]

		if verbose:
			print(f"\n[Cluster {cid}] {len(cluster_texts)} labels:\n{cluster_texts}")
		
		# Compute centroid
		centroid = cluster_embeddings.mean(axis=0, keepdims=True)
		similarities = cosine_similarity(centroid, cluster_embeddings)[0]
		
		# Frequency-Weighted Canonical Selection
		if original_label_counts is not None and len(original_label_counts) > 0 and len(cluster_texts) > 1:
			# Get label frequencies
			label_freqs = np.array([original_label_counts.get(lbl, 1) for lbl in cluster_texts])
			
			# Normalize frequencies to [0, 1] using log-scale
			freq_scores = np.log1p(label_freqs) / np.log1p(label_freqs.max())
			
			# Hybrid scoring: 70% similarity, 30% frequency
			combined_scores = 0.7 * similarities + 0.3 * freq_scores
			best_idx = combined_scores.argmax()
			pure_sim_idx = similarities.argmax()
			
			# Safety check - require minimum 3x gain
			if best_idx != pure_sim_idx:
				freq_gain = label_freqs[best_idx] / max(label_freqs[pure_sim_idx], 1)
				
				# Only override similarity if frequency gain is meaningful (≥3x)
				if freq_gain < 3.0:
					best_idx = pure_sim_idx  # Revert to pure similarity choice
			
			# Track changes (after the safety check)
			if best_idx != pure_sim_idx:
				freq_changed_count += 1
				
				# Calculate impact metrics
				sim_loss = (similarities[pure_sim_idx] - similarities[best_idx]) / similarities[pure_sim_idx]
				freq_gain = label_freqs[best_idx] / max(label_freqs[pure_sim_idx], 1)
				
				total_sim_loss.append(sim_loss)
				total_freq_gain.append(freq_gain)
				
				# Track questionable trades for inspection
				if sim_loss > 0.10 or freq_gain < 3.0:
						questionable_examples.append({
							'cluster_id': cid,
							'pure_choice': cluster_texts[pure_sim_idx],
							'freq_choice': cluster_texts[best_idx],
							'pure_freq': label_freqs[pure_sim_idx],
							'freq_freq': label_freqs[best_idx],
							'pure_sim': similarities[pure_sim_idx],
							'freq_sim': similarities[best_idx],
							'sim_loss': sim_loss,
							'freq_gain': freq_gain,
							'cluster_size': len(cluster_texts),
							'cluster_labels': cluster_texts
						})
				
				if verbose:
					print(f"Frequency weighting changed selection:")
					print(f"  Pure similarity would pick: {cluster_texts[pure_sim_idx]} (sim={similarities[pure_sim_idx]:.4f}, freq={label_freqs[pure_sim_idx]})")
					print(f"  Frequency-weighted picks: {cluster_texts[best_idx]} (sim={similarities[best_idx]:.4f}, freq={label_freqs[best_idx]})")
		else:
			# Fallback: pure similarity (original method)
			best_idx = similarities.argmax()
		
		canonical = cluster_texts[best_idx]

		if verbose:
			print(f"\t=> Selected Canonical: {canonical} (sim={similarities[best_idx]:.4f})")
		
		cluster_canonicals[cid] = {
			'canonical': canonical,
			'score': float(similarities[best_idx]),
			'size': len(cluster_texts)
		}
		
	
	print(f"\n[CLUSTERING] {len(cluster_canonicals)} cluster canonicals computed in {time.time()-t0:.1f} sec.")
	print(f"-"*100)

	print("\nFREQUENCY WEIGHTING IMPACT ANALYSIS")
	total_clusters = len(df.cluster.unique())
	print(f"  Total clusters analyzed: {total_clusters}")
	print(f"  Clusters where frequency changed the canonical: {freq_changed_count} ({freq_changed_count/total_clusters*100:.1f}%)")

	if total_sim_loss:
		print(f"\nSIMILARITY LOSS IMPACT:")
		print(f"  Average  {np.mean(total_sim_loss)*100:.2f}%")
		print(f"  Median   {np.median(total_sim_loss)*100:.2f}%")
		print(f"  Max      {np.max(total_sim_loss)*100:.2f}%")
		print(f"  Min      {np.min(total_sim_loss)*100:.2f}%")
		
		print(f"\nFREQUENCY GAIN BENEFIT:")
		print(f"  Average {np.mean(total_freq_gain):.1f}x")
		print(f"  Median  {np.median(total_freq_gain):.1f}x")
		print(f"  Max     {np.max(total_freq_gain):.1f}x")
		print(f"  Min     {np.min(total_freq_gain):.1f}x")
		
		print(f"\nQUALITY ASSESSMENT:")
		excellent_trades = sum(1 for s, f in zip(total_sim_loss, total_freq_gain) if s < 0.03 and f > 10)
		good_trades = sum(1 for s, f in zip(total_sim_loss, total_freq_gain) if s < 0.05 and f > 5)
		questionable_trades = sum(1 for s, f in zip(total_sim_loss, total_freq_gain) if s > 0.10 or f < 2)
		
		print(f"  Excellent trades (<3% sim loss, >10x freq gain): {excellent_trades:<10} ({excellent_trades/freq_changed_count*100:.1f}%)")
		print(f"  Good trades (<5% sim loss, >5x freq gain):       {good_trades:<10} ({good_trades/freq_changed_count*100:.1f}%)")
		print(f"  Questionable trades (>10% sim loss or <2x gain): {questionable_trades:<10} ({questionable_trades/freq_changed_count*100:.1f}%)")
		
		if questionable_trades > 0 and verbose:
			print(f"\n[WARNING] {questionable_trades} questionable trades detected:")
			print(f"\t=> Consider adjusting weighting (currently 70/30) if this is high\n")
			print(f"{'Cluster':<10} {'Pure Sim Choice':<35} {'Freq Weight Choice':<35} {'Sim Loss(%)':<15} {'Freq Gain'}")
			print("-" * 110)

			for ex in sorted(questionable_examples, key=lambda x: x['sim_loss'], reverse=True):
				pure_label = ex['pure_choice'][:32]
				freq_label = ex['freq_choice'][:32]
				print(f"{ex['cluster_id']:<10} {pure_label:<35} {freq_label:<35} {ex['sim_loss']*100:<15.1f} {ex['freq_gain']:.1f}x")

			# Categorize questionable trades
			high_loss_low_gain = [ex for ex in questionable_examples if ex['sim_loss'] > 0.10 and ex['freq_gain'] < 2]
			high_loss_good_gain = [ex for ex in questionable_examples if ex['sim_loss'] > 0.10 and ex['freq_gain'] >= 2]
			low_loss_low_gain = [ex for ex in questionable_examples if ex['sim_loss'] <= 0.10 and ex['freq_gain'] < 2]
			
			print(f"\nBREAKDOWN OF QUESTIONABLE TRADES:")
			print(f"Type A: High loss (>10%) + Low gain (<2x):   {len(high_loss_low_gain):<10}{len(high_loss_low_gain)/questionable_trades:<10.4f}BAD")
			print(f"Type B: High loss (>10%) + Good gain (≥2x):  {len(high_loss_good_gain):<10}{len(high_loss_good_gain)/questionable_trades:<10.4f}DEBATABLE")
			print(f"Type C: Low loss  (≤10%) + Low gain (<2x):   {len(low_loss_low_gain):<10}{len(low_loss_low_gain)/questionable_trades:<10.4f}UNNECESSARY")
		else:
			print(f"\nAll trades are high-quality!")
		
		# Overall verdict
		avg_sim_loss_pct = np.mean(total_sim_loss) * 100
		avg_freq_gain = np.mean(total_freq_gain)
		
		print(f"\nOVERALL VERDICT:")
		if avg_sim_loss_pct < 3 and avg_freq_gain > 50:
				print(f"  ✅ EXCELLENT: Small quality cost ({avg_sim_loss_pct:.1f}%) for huge frequency benefit ({avg_freq_gain:.0f}x)")
		elif avg_sim_loss_pct < 5 and avg_freq_gain > 10:
				print(f"  ✅ GOOD: Acceptable quality cost ({avg_sim_loss_pct:.1f}%) for strong frequency benefit ({avg_freq_gain:.0f}x)")
		elif avg_sim_loss_pct < 8 and avg_freq_gain > 5:
				print(f"  ⚠️  ACCEPTABLE: Moderate quality cost ({avg_sim_loss_pct:.1f}%) for moderate frequency benefit ({avg_freq_gain:.0f}x)")
		else:
				print(f"  ❌ POOR: High quality cost ({avg_sim_loss_pct:.1f}%) for limited frequency benefit ({avg_freq_gain:.0f}x)")
				print(f"     Consider reducing frequency weight from 0.3 to 0.2")
	else:
		print("\n  ℹ️  Frequency weighting made no changes (all clusters picked highest similarity)")

	print("="*100)

	df['canonical'] = df['cluster'].map(lambda c: cluster_canonicals[c]['canonical'])

	# ── Sanity check: Verify canonical belongs to its cluster ──────────────
	if verbose:
		print("\n[SANITY CHECK] Verifying canonical labels belong to their clusters...")
	
	mismatches = 0
	for cid, info in cluster_canonicals.items():
		cluster_labels_for_cid = df[df['cluster'] == cid]['label'].tolist()
		if info['canonical'] not in cluster_labels_for_cid:
			mismatches += 1
			# Fallback to the first label in the cluster
			fallback = cluster_labels_for_cid[0]
			if verbose:
				print(f"  ⚠️  Cluster {cid}: canonical '{info['canonical']}' not in cluster {cluster_labels_for_cid[:5]}... — using fallback '{fallback}'")
			cluster_canonicals[cid]['canonical'] = fallback
			# Update dataframe
			df.loc[df['cluster'] == cid, 'canonical'] = fallback
	
	if verbose:
		if mismatches > 0:
			print(f"  Fixed {mismatches} canonical mismatches")
		else:
			print(f"  ✅ All canonicals verified")

	df, X_clean, removed_labels = remove_problematic_cluster_labels(
		df=df,
		embeddings=X,
		low_cohesion_threshold=0.50,
		poor_canonical_threshold=0.60,
		verbose=True
	)

	out_csv = clusters_fname.replace(".csv", "_semantic_consolidation_agglomerative.csv")
	df.to_csv(out_csv, index=False)
	
	unique_labels_array = df['label'].values  # 36,657 labels
	cluster_labels = df['cluster'].values      # 36,657 cluster assignments
	canonical_map = df.groupby('cluster')['canonical'].first().to_dict()

	print("\nCOMPREHENSIVE CLUSTER QUALITY")
	print(f"  ├─ Updated cluster_labels: {len(np.unique(cluster_labels))} unique clusters")
	print(f"  ├─ Updated canonical_map: {len(canonical_map)} mappings")
	print(f"  ├─ unique_labels_array: {type(unique_labels_array)} {unique_labels_array.shape}")
	print(f"  ├─ cluster_labels: {type(cluster_labels)} {cluster_labels.shape}")
	print(f"  ├─ label_freq_dict: {len(label_freq_dict)} labels with frequencies")
	print(f"  ├─ df reports: {df['cluster'].nunique()} clusters")
	print(f"  └─ cluster_labels reports: {len(np.unique(cluster_labels))} clusters")
	
	if df['cluster'].nunique() != len(np.unique(cluster_labels)):
		print(f"[WARNING] Mismatch detected! Analysis may be stale!")
	else:
		print(f"All consistent!")

	results = analyze_cluster_quality(
		embeddings=X_clean,									# 36,657 embeddings (matches!)
		labels=unique_labels_array,					# 36,657 labels
		cluster_assignments=cluster_labels,	# 36,657 assignments
		canonical_labels=canonical_map,
		original_label_counts=label_freq_dict,
		output_dir=os.path.dirname(clusters_fname),
		verbose=verbose,
	)

	cluster_quality_csv = clusters_fname.replace(".csv", "_cluster_quality_metrics.csv")
	results['per_cluster_metrics'].to_csv(cluster_quality_csv, index=False)

	if results['problematic_clusters']:
		if verbose:
			print(f"\n[WARNING] {len(results['problematic_clusters'])} types of problematic clusters detected! => Exporting for manual review")
		all_problematic_ids = list()
		for issue in results['problematic_clusters']:
			if issue['severity'] in ['HIGH', 'MEDIUM']:
				all_problematic_ids.extend(issue['cluster_ids'])
	
		if all_problematic_ids:
			problematic_csv = clusters_fname.replace(".csv", "_problematic_clusters_review.csv")
			export_problematic_clusters(
				labels=unique_labels_array,
				cluster_assignments=cluster_labels,
				canonical_labels=canonical_map,
				problematic_cluster_ids=list(set(all_problematic_ids)),
				output_path=problematic_csv
			)

	if verbose:
		print(f"Clustered {len(df)} labels into {df['cluster'].nunique()} clusters")
		print(f"{type(df)} {df.shape} {list(df.columns)}")
		print(df.head(15))
		print(df.info())
		print(f"[CLUSTERING] Total Elapsed Time: {time.time()-st_t:.1f} sec")
		print("="*60)

	return df


def _load_vlm_old(
	model_id: str,
	use_quantization: bool = False,
	quantization_bits: int = 8,
	force_multi_gpu: bool = False,
	verbose: bool = False,
) -> Tuple[tfs.PreTrainedTokenizerBase, torch.nn.Module]:
	"""
	Load a Vision-Language Model (VLM) with optimal settings.
	
	Implements intelligent device strategy:
	1. For small models (<20GB): Single GPU for speed
	2. For large models (>=20GB): Multi-GPU distribution
	3. Adaptive VRAM buffering based on GPU size
	4. Quantization-aware memory allocation
	5. Avoids disk offloading at all costs
	
	Args:
		model_id: HuggingFace model identifier
		use_quantization: Whether to use quantization
		quantization_bits: Quantization bits (4 or 8)
		force_multi_gpu: Force multi-GPU distribution (for large models)
		verbose: Enable verbose logging
	
	Returns:
		Tuple of (processor, model)
	"""
	if verbose:
		print(f"\n{'='*110}")
		print(f"[MODEL] Loading {model_id} on cache_dir: {cache_directory.get(USER)}")

	# ========== Version and CUDA info ==========
	n_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
	if verbose:
		print(f"[VERSIONS] torch : {torch.__version__} transformers: {tfs.__version__}")
		print(f"[INFO] CUDA available?        : {torch.cuda.is_available()} {n_gpus} GPU(s) available: {[torch.cuda.get_device_name(i) for i in range(n_gpus)]}")
		if torch.cuda.is_available():
			cur = torch.cuda.current_device()
			major, minor = torch.cuda.get_device_capability(cur)
			print(f"[INFO] Compute capability     : {major}.{minor}")
			print(f"[INFO] BF16 support?          : {torch.cuda.is_bf16_supported()}")
			print(f"[INFO] CUDA memory allocated  : {torch.cuda.memory_allocated(cur)//(1024**2)} MiB")
			print(f"[INFO] CUDA memory reserved   : {torch.cuda.memory_reserved(cur)//(1024**2)} MiB")
		else:
			print("[INFO] Running on CPU only")
	
	# ========== HuggingFace login ==========
	try:
		if verbose:
			print(f"[INFO] Logging in to HuggingFace Hub...")
		huggingface_hub.login(token=hf_tk)
	except Exception as e:
		print(f"<!> Failed to login to HuggingFace Hub: {e}")
		raise e
	
	# ========== Load config ==========
	config = tfs.AutoConfig.from_pretrained(model_id, trust_remote_code=True)
	if verbose:
		print(f"[INFO] {model_id} Config summary")
		print(f"   • model_type        : {config.model_type}")
		print(f"   • architectures     : {config.architectures}")
		print(f"   • dtype (if set)    : {config.dtype}")
		print()
	
	# ========== Determine model class ==========
	model_cls = None
	if config.architectures:
		cls_name = config.architectures[0]
		if hasattr(tfs, cls_name):
			model_cls = getattr(tfs, cls_name)
	
	if model_cls is None:
		raise ValueError(f"Unable to locate model class for architecture(s): {config.architectures}")
		
	dtype = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float16
	if verbose:
		print(f"[INFO] {model_id} Dtype selection: {dtype}")
	
	# ========== Optimal attention implementation ==========
	def _optimal_attn_impl(m_id: str) -> str:
		"""Select best available attention implementation."""
		if not torch.cuda.is_available():
			return "eager"
		
		flash_ok = False
		try:
			import flash_attn
			major, _ = torch.cuda.get_device_capability()
			flash_ok = major >= 8
		except Exception as e:
			if verbose:
				print(f"[WARN] Flash Attention unavailable: {type(e).__name__}")
			traceback.print_exc()
		
		if flash_ok:
			return "flash_attention_2"

		# torch >= 2.0.0 has SDPA
		if torch.__version__ >= "2.0.0":
			if verbose:
				print(f"[INFO] Using SDPA attention (torch {torch.__version__})")
			return "sdpa"

		return "eager"
	
	attn_impl = _optimal_attn_impl(model_id)
	if verbose:
		print(f"[INFO] {model_id} Attention implementation: {attn_impl}")
	
	# ========== Quantization config ==========
	quantization_config = None
	if use_quantization:
		if quantization_bits == 8:
			quantization_config = tfs.BitsAndBytesConfig(
				load_in_8bit=True,
				bnb_8bit_compute_dtype=dtype,
				llm_int8_enable_fp32_cpu_offload=False, # avoid offloading to CPU
			)
		elif quantization_bits == 4:
			quantization_config = tfs.BitsAndBytesConfig(
				load_in_4bit=True,
				bnb_4bit_quant_type="nf4",
				bnb_4bit_compute_dtype=torch.bfloat16,
				bnb_4bit_use_double_quant=True,
			)
		else:
			raise ValueError(f"quantization_bits must be 4 or 8, got {quantization_bits}")
		
		if verbose:
			print(f"[INFO] {model_id} Quantization enabled")
			print(f"\t• Bits                : {quantization_bits}")
			print(f"\t• Config object type  : {type(quantization_config).__name__}")
	
	# ========== Processor loading ==========
	processor = tfs.AutoProcessor.from_pretrained(
		model_id,
		use_fast=True,
		trust_remote_code=True,
		cache_dir=cache_directory[USER],
		quantization_config=quantization_config,
	)
	if verbose:
		print(f"[INFO] {model_id} Processor: {processor.__class__.__name__}")
	
	# Extract tokenizer
	if hasattr(processor, "tokenizer"):
		tokenizer = processor.tokenizer
	elif hasattr(processor, "text_tokenizer"):
		tokenizer = processor.text_tokenizer
	else:
		raise ValueError("Unable to locate tokenizer in processor")
	if hasattr(tokenizer, "padding_side") and tokenizer.padding_side is not None:
		tokenizer.padding_side = "left"
	
	# def get_estimated_gb_size(m_id: str) -> float:
	# 	info = huggingface_hub.model_info(m_id, token=hf_tk)
	# 	try:
	# 		if hasattr(info, "safetensors") and info.safetensors:
	# 			total_bytes = info.safetensors.total
	# 			if total_bytes > 0:
	# 				size_gb = total_bytes / (1024 ** 3)
	# 				return size_gb
	# 	except Exception as e:
	# 		print(f"<!> Failed to estimate model size from safetensors: {e}")
	# 		raise e


	def _model_info_to_dict(info):
			"""Version‑agnostic conversion of ModelInfo → plain dict."""
			if hasattr(info, "model_dump"):
					return info.model_dump()
			if hasattr(info, "dict"):
					return info.dict()
			if hasattr(info, "to_dict"):
					return info.to_dict()
			# Fallback – public attributes only
			return {k: v for k, v in vars(info).items() if not k.startswith("_")}

	def get_estimated_gb_size(m_id: str) -> float:
		info = huggingface_hub.model_info(m_id, token=hf_tk, files_metadata=True)
		print(type(info))
		print(info)
		# Method 1: safetensors metadata (some models have this)
		if hasattr(info, "safetensors") and info.safetensors:
			print(f"[INFO] {m_id} has safetensors metadata")
			total_bytes = getattr(info.safetensors, "total", None)
			if total_bytes and total_bytes > 0:
				return total_bytes / (1024 ** 3)
		
		# Method 2: sum individual weight file sizes
		if info.siblings:
			print(f"[INFO] {m_id} has {len(info.siblings)} siblings")
			total_bytes = sum(
				s.size for s in info.siblings
				if s.size is not None and (
					s.rfilename.endswith(".safetensors") or
					s.rfilename.endswith(".bin")
				)
			)
			if total_bytes > 0:
				return total_bytes / (1024 ** 3)
		raise ValueError(f"Could not estimate size for {m_id}")

	estimated_size_gb = get_estimated_gb_size(model_id)
	
	if verbose:
		print(f"[INFO] {model_id} Estimated size: {estimated_size_gb:.2f} GB (fp16)")
	
	# ========== Dynamic Device Strategy with Adaptive VRAM Buffering ==========
	max_memory = {}
	
	if n_gpus > 0:
		total_vram_available = 0
		gpu_vram = []
		
		for i in range(n_gpus):
			props = torch.cuda.get_device_properties(i)
			if verbose:
				print(f"GPU {i}: {props}")
			vram_gb = props.total_memory / (1024**3)
			gpu_vram.append(vram_gb)
			total_vram_available += vram_gb
		
		# ADAPTIVE BUFFER: Scale based on GPU size
		# Small GPUs (<10GB): 0.7GB buffer
		# Medium GPUs (10-20GB): 2GB buffer
		# Large GPUs (>20GB): 4GB buffer
		if gpu_vram[0] < 10:
			vram_buffer_gb = 0.7
		elif gpu_vram[0] < 20:
			vram_buffer_gb = 2.0
		else:
			vram_buffer_gb = 4.0
		if verbose:
			print(f"[INFO] VRAM buffer: {vram_buffer_gb:.2f} GB")

		# For quantization, reduce buffer further
		if use_quantization:
			vram_buffer_gb = max(0.5, vram_buffer_gb * 0.5)
			if verbose:
				print(f"[INFO] Quantization enabled - reducing VRAM buffer to {vram_buffer_gb:.1f} GB")
				
		# Adjust estimated size for quantization
		adjusted_size = estimated_size_gb
		if use_quantization:
			if quantization_bits == 8:
				adjusted_size = estimated_size_gb * 0.5
			elif quantization_bits == 4:
				adjusted_size = estimated_size_gb * 0.25
			
			if verbose:
				print(f"[INFO] Adjusted size for {quantization_bits}-bit quantization: {adjusted_size:.1f} GB")
		
		# ========== PRE-FLIGHT VRAM VALIDATION ==========
		# Account for overhead: model weights + activations + gradients + overhead
		# Rule of thumb: need X.Xx model size for inference (2x for training)
		INFERENCE_OVERHEAD_MULTIPLIER = 1.5
		required_vram = adjusted_size * INFERENCE_OVERHEAD_MULTIPLIER
		usable_vram = total_vram_available - (n_gpus * vram_buffer_gb)

		if verbose:
			print(f"\n[VRAM CHECK] Pre-flight validation:")
			print(f"\t• Estimated Model size (fp16): {adjusted_size:.1f} GB (with {INFERENCE_OVERHEAD_MULTIPLIER}x overhead): {required_vram:.1f} GB")
			print(f"\t• Available VRAM (total):      {total_vram_available:.1f} GB")
			print(f"\t• Available VRAM (usable):     {usable_vram:.1f} GB ({n_gpus}x GPU(s), {vram_buffer_gb:.1f} GB buffer per GPU)")

		# Check if model will fit
		if required_vram > usable_vram:
			print("\n" + "="*80)
			print("❌ INSUFFICIENT VRAM ERROR")
			print("="*80)
			print(f"\nModel: {model_id}")
			print(f"Estimated Model size: {adjusted_size:.1f} GB")
			print(f"Required VRAM (with overhead): {required_vram:.1f} GB")
			print(f"Available VRAM: {usable_vram:.1f} GB ({n_gpus}x GPUs)")
			print(f"\nDeficit: {required_vram - usable_vram:.1f} GB SHORT")
			print("\nSOLUTIONS:")
			
			if not use_quantization:
				print("\n1. ✅ ENABLE QUANTIZATION (Recommended):")
				print("   use_quantization=True, quantization_bits=8")
				quant8_size = estimated_size_gb * 0.5
				quant8_required = quant8_size * INFERENCE_OVERHEAD_MULTIPLIER
				quant8_fits = "✅ YES" if quant8_required < usable_vram else "❌ NO, try 4-bit"
				print(f"   → Reduces size to ~{quant8_size:.1f} GB")
				print(f"   → Required VRAM: ~{quant8_required:.1f} GB")
				print(f"   → Will fit: {quant8_fits}")
				
				print("\n2. ⚠️  ENABLE 4-BIT QUANTIZATION (More aggressive):")
				print("   use_quantization=True, quantization_bits=4")
				quant4_size = estimated_size_gb * 0.25
				quant4_required = quant4_size * INFERENCE_OVERHEAD_MULTIPLIER
				print(f"   → Reduces size to ~{quant4_size:.1f} GB")
				print(f"   → Required VRAM: ~{quant4_required:.1f} GB")
				print(f"   → Will fit: ✅ YES")
			else:
				if quantization_bits == 8:
					print("\n1. ⚠️  TRY 4-BIT QUANTIZATION:")
					print("   quantization_bits=4")
					quant4_size = estimated_size_gb * 0.25
					quant4_required = quant4_size * INFERENCE_OVERHEAD_MULTIPLIER
					print(f"   → Reduces size to ~{quant4_size:.1f} GB")
					print(f"   → Required VRAM: ~{quant4_required:.1f} GB")
				
				print("\n2. 🔄 USE LARGER GPU:")
				print("   • A100 80GB available")
				print("   • Switch to Mahti gpusmall partition")
				
				print("\n3. 📉 USE SMALLER MODEL:")
				print("   • Qwen3-VL-8B-Instruct (~16 GB)")
				print("   • Qwen2.5-VL-7B-Instruct (~14 GB)")
			
			print("\n" + "="*80 + "\n")
			
			raise RuntimeError(
				f"Model requires {required_vram:.2f} GB but only {usable_vram:.2f} GB available. "
				f"Enable quantization or use larger GPU."
			)

		if verbose:
			print(f"[VRAM] PASSED: Model will fit!")

		# Decision: Single GPU vs Multi GPU
		single_gpu_capacity = gpu_vram[0] - vram_buffer_gb
		if verbose:
			print(f"\t• Single GPU capacity: {single_gpu_capacity:.1f} GB (GPU VRAM: {gpu_vram[0]:.1f} GB - {vram_buffer_gb:.1f} GB buffer)")
		is_large_model = adjusted_size >= 20
		if verbose:
			print(f"\t• is {model_id} Large? ({adjusted_size:.1f} > 20GB) : {is_large_model}")
		use_single_gpu = (
			not force_multi_gpu and
			not is_large_model and  # Don't use single GPU for large models
			adjusted_size < single_gpu_capacity * 0.8 and  # 80% safety margin
			(n_gpus == 1 or adjusted_size < 20)
		)
		
		if use_single_gpu:
			max_memory[0] = f"{max(1, single_gpu_capacity):.0f}GB"
			strategy_desc = f"Single GPU (GPU 0, limit: {max_memory[0]})"
		else:
			# Multi-GPU distribution [Model Parallelism]
			for i in range(n_gpus):
				# Smaller buffer on secondary GPUs
				if gpu_vram[i] < 10:
					buffer = vram_buffer_gb if i == 0 else 0.5
				else:
					buffer = vram_buffer_gb if i == 0 else 2
				
				if use_quantization:
					buffer = buffer * 0.5
				
				max_memory[i] = f"{max(1, gpu_vram[i] - buffer):.0f}GB"
			
			total_usable = sum(float(v.replace('GB', '')) for v in max_memory.values())
			strategy_desc = f"{model_id} is too large ({adjusted_size:.2f} GB + {INFERENCE_OVERHEAD_MULTIPLIER:.1f}x overhead = {required_vram:.2f} GB) to fit in a single GPU ({single_gpu_capacity:.2f} GB) => Multi-GPU [Model Parallelism] ({n_gpus} Available GPUs, {total_usable:.0f}GB total)"
			
			if verbose:
				print(f"[INFO] Using multi-GPU strategy:")
				print(f"• Estimated model size: {estimated_size_gb:.1f} GB (fp16)")
				if use_quantization:
					print(f"• Adjusted for quantization: {adjusted_size:.1f} GB")
				print(f"• Single GPU capacity: {single_gpu_capacity:.1f} GB")
				print(f"• Total VRAM: {total_vram_available:.1f} GB")
				if force_multi_gpu:
					print(f"• Reason: force_multi_gpu=True")
	else:
		strategy_desc = "CPU (no GPUs)"
	
	if verbose:
		print(f"\n[INFO] {strategy_desc}")
		if max_memory:
			print(f"Max memory per GPU:")
			for gpu_id, limit in max_memory.items():
				print(f"\tGPU {gpu_id}: {limit}")
	
	# ========== Base Model Loading Kwargs ==========
	base_model_kwargs: Dict[str, Any] = {
		"low_cpu_mem_usage": True,
		"trust_remote_code": True,
		"cache_dir": cache_directory[USER],
		"attn_implementation": attn_impl,
		"dtype": dtype,
	}
	
	if use_quantization:
		base_model_kwargs["quantization_config"] = quantization_config
	
	# ========== Load Model ==========
	model = None
	try:
		if n_gpus > 0:
			model = model_cls.from_pretrained(
				model_id,
				**base_model_kwargs,
				device_map="auto",
				max_memory=max_memory,
			)
		else:
			model = model_cls.from_pretrained(
				model_id,
				**base_model_kwargs,
			)	
	except Exception as e:
		if verbose:
			print(f"[ERROR] Failed to load model: {e}")
		raise e
	
	model.eval()
	
	# ========== Model Info & Verification ==========
	if verbose:
		print(f"\n[MODEL] {model_id} {model.__class__.__name__}")
		try:
			first_param = next(model.parameters())
			print(f"   • First parameter dtype: {first_param.dtype}")
			print(f"   • First parameter device: {first_param.device}")
		except StopIteration:
			pass
		
		total_params = sum(p.numel() for p in model.parameters())
		approx_fp16_gb = total_params * 2 / (1024 ** 3)
		approx_fp8_gb = total_params * 1 / (1024 ** 3)
		approx_fp4_gb = total_params * 0.5 / (1024 ** 3)
		
		print(f"   • Total parameters: {total_params:,}")
		print(f"   • Actual model size (fp16): {approx_fp16_gb:.2f} GB")
		if use_quantization:
			if quantization_bits == 8:
				print(f"   • Actual model size (int8): {approx_fp8_gb:.2f} GB")
			elif quantization_bits == 4:
				print(f"   • Actual model size (int4): {approx_fp4_gb:.2f} GB")
		
		# Validate estimation
		estimation_error = abs(estimated_size_gb - approx_fp16_gb) / approx_fp16_gb * 100
		if estimation_error > 50:
			print(f"   ⚠️  WARNING: Size estimation was off by {estimation_error:.0f}%!")
			print(f"      Estimated: {estimated_size_gb:.1f} GB, Actual: {approx_fp16_gb:.1f} GB")
		
		if hasattr(model, "hf_device_map"):
			dm = model.hf_device_map
			
			# Check for disk offloading
			disk_layers = [k for k, v in dm.items() if v == "disk"]
			cpu_layers = [k for k, v in dm.items() if v == "cpu"]
			
			if disk_layers:
				print(f"\n{'='*70}")
				print(f"❌ CRITICAL WARNING: {len(disk_layers)} layers on DISK!")
				print(f"{'='*70}")
				print(f"This will cause 100-1000x slowdown!")
				print(f"\nSOLUTIONS:")
				print(f"  1. Use quantization: use_quantization=True, quantization_bits=8")
				print(f"  2. Force multi-GPU: force_multi_gpu=True")
				print(f"  3. Use smaller model variant")
				print(f"  4. Use 4-bit quantization for even more memory savings")
				print(f"{'='*70}\n")
			
			if cpu_layers:
				print(f"\n⚠️  WARNING: {len(cpu_layers)} layers on CPU (slower than GPU)")
			
			# Count GPU distribution
			gpu_counts = {}
			for layer_name, device in dm.items():
				if isinstance(device, int):
					gpu_counts[device] = gpu_counts.get(device, 0) + 1
			
			if gpu_counts:
				print(f"\n[INFO] GPU Distribution:")
				total_gpu_layers = sum(gpu_counts.values())
				for gpu_id in sorted(gpu_counts.keys()):
					count = gpu_counts[gpu_id]
					pct = count / total_gpu_layers * 100 if total_gpu_layers > 0 else 0
					print(f"   • GPU {gpu_id}: {count} layers ({pct:.1f}%)")
			
			# Show device map only if there are issues
			if disk_layers or cpu_layers:
				print(f"\n[INFO] Device map (showing problematic layers):")
				for k, v in dm.items():
					if v in ["disk", "cpu"]:
						print(f"   {k}: {v}")
			elif not disk_layers and not cpu_layers:
				print(f"\n✅ All layers on GPU - optimal performance!")
		print(f"[MODEL] Loading of {model_id} complete!")
		print(f"{'='*110}\n")

	return processor, model

def _load_llm_old(
	model_id: str,
	use_quantization: bool = False,
	quantization_bits: int = 8,
	force_multi_gpu: bool = False,
	verbose: bool = False,
) -> Tuple[tfs.PreTrainedTokenizerBase, torch.nn.Module]:
	"""
	Load a Large Language Model with optimal device placement.
	
	Implements intelligent device strategy:
	1. For small models (<20GB): Single GPU for speed
	2. For large models (>=20GB): Multi-GPU distribution
	3. Adaptive VRAM buffering based on GPU size
	4. Quantization-aware memory allocation
	5. Avoids disk offloading at all costs
	
	Args:
		model_id: HuggingFace model identifier
		use_quantization: Whether to use quantization
		quantization_bits: Quantization bits (4 or 8)
		force_multi_gpu: Force multi-GPU distribution (for large models)
		verbose: Enable verbose logging
	
	Returns:
		Tuple of (tokenizer, model)
	"""
	if verbose:
		print(f"\n{'='*110}")
		print(f"[MODEL] Loading {model_id} on cache_dir: {cache_directory.get(USER)}")

	# ========== Version and CUDA info ==========
	n_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
	if verbose:
		print(f"[VERSIONS] torch : {torch.__version__} transformers: {tfs.__version__}")
		print(f"[INFO] CUDA available?        : {torch.cuda.is_available()} {n_gpus} GPU(s) available: {[torch.cuda.get_device_name(i) for i in range(n_gpus)]}")
		if torch.cuda.is_available():
			cur = torch.cuda.current_device()
			major, minor = torch.cuda.get_device_capability(cur)
			print(f"[INFO] Compute capability     : {major}.{minor}")
			print(f"[INFO] BF16 support?          : {torch.cuda.is_bf16_supported()}")
			print(f"[INFO] CUDA memory allocated  : {torch.cuda.memory_allocated(cur)//(1024**2)} MiB")
			print(f"[INFO] CUDA memory reserved   : {torch.cuda.memory_reserved(cur)//(1024**2)} MiB")
		else:
			print("[INFO] Running on CPU only")

	# ========== HuggingFace login ==========
	try:
		if verbose:
			print(f"[LOGIN INFO] HuggingFace Hub...")
		huggingface_hub.login(token=hf_tk)
	except Exception as e:
		print(f"<!> Failed to login to HuggingFace Hub:\n{e}")
		raise e

	# ========== Load config ==========
	config = tfs.AutoConfig.from_pretrained(model_id, trust_remote_code=True)
	if verbose:
		print(f"[INFO] {model_id} Config summary")
		print(f"   • model_type        : {config.model_type}")
		print(f"   • architectures     : {config.architectures}")
		print(f"   • dtype (if set)    : {config.dtype}")
		print()
	
	# ========== Determine model class ==========
	model_cls = None
	use_auto_model = False
	
	if config.architectures:
		cls_name = config.architectures[0]
		if hasattr(tfs, cls_name):
			model_cls = getattr(tfs, cls_name)
			if verbose:
				print(f"[INFO] Resolved model class from transformers → {model_cls.__name__}\n")
		else:
			# Custom architecture - will use AutoModelForCausalLM
			use_auto_model = True
			if verbose:
				print(f"[INFO] Custom architecture detected: {cls_name}")
				print(f"[INFO] Will use AutoModelForCausalLM with trust_remote_code=True\n")
	else:
		# No architecture specified - use AutoModelForCausalLM
		use_auto_model = True
		if verbose:
			print(f"[INFO] No architecture specified in config")
			print(f"[INFO] Will use AutoModelForCausalLM\n")

	dtype = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float16
	if verbose:
		print(f"[INFO] {model_id} Dtype selection: {dtype}")

	def _optimal_attn_impl(m_id: str) -> str:
		"""Select best available attention implementation."""
		if not torch.cuda.is_available():
			return "eager"
		
		major, minor = torch.cuda.get_device_capability()
		compute_cap = major + minor / 10
		
		# Flash Attention 2 requires Ampere or newer (compute >= 8.0)
		if compute_cap >= 8.0:
			try:
				import flash_attn
				if verbose:
					print(f"[INFO] Flash Attention 2 available (compute {compute_cap})")
				return "flash_attention_2"
			except ImportError:
				if verbose:
					print(f"[WARN] Flash Attention 2 not installed (pip install flash-attn)")
		
		# For older GPUs (Volta/Turing), use SDPA (PyTorch native, faster than eager)
		if compute_cap >= 7.0:
			if torch.__version__ >= "2.0.0":
				if verbose:
					print(f"[INFO] Using SDPA attention (compute {compute_cap}, PyTorch {torch.__version__})")
				return "sdpa"		
		if verbose:
			print(f"[INFO] Using eager attention (compute {compute_cap})")
		return "eager"

	attn_impl = _optimal_attn_impl(model_id)
	if verbose:
		print(f"[INFO] {model_id} Attention implementation: {attn_impl}")

	# ========== Quantization config ==========
	quantization_config = None
	if use_quantization:
		if quantization_bits == 8:
			quantization_config = tfs.BitsAndBytesConfig(
				load_in_8bit=True,
				bnb_8bit_compute_dtype=dtype,
				llm_int8_enable_fp32_cpu_offload=False,  # avoid offloading to CPU
			)
		elif quantization_bits == 4:
			quantization_config = tfs.BitsAndBytesConfig(
				load_in_4bit=True,
				bnb_4bit_quant_type="nf4",
				bnb_4bit_compute_dtype=torch.bfloat16,
				bnb_4bit_use_double_quant=True,
			)
		else:
			raise ValueError(f"quantization_bits must be 4 or 8, got {quantization_bits}")
		
		if verbose:
			print(f"[INFO] {model_id} Quantization enabled")
			print(f"\t• Bits                : {quantization_bits}")
			print(f"\t• Config object type  : {type(quantization_config).__name__}")
	
	# ========== Tokenizer loading ==========
	tokenizer = None
	try:
		tokenizer = tfs.AutoTokenizer.from_pretrained(
			model_id,
			use_fast=True,
			trust_remote_code=True,
			cache_dir=cache_directory[USER],
		)
	except (KeyError, ValueError, OSError) as exc:
		if verbose:
			print(f"[WARN] AutoTokenizer failed: {exc}")
			print("[INFO] Trying specific tokenizer classes...")
		
		fallback_exc = None
		candidate_tokenizer_classes = [
			getattr(tfs, "MistralTokenizer", None),
			getattr(tfs, "MistralTokenizerFast", None),
			getattr(tfs, "LlamaTokenizer", None),
			getattr(tfs, "LlamaTokenizerFast", None),
		]
		
		candidate_tokenizer_classes = [cls for cls in candidate_tokenizer_classes if cls is not None]
		
		for TokCls in candidate_tokenizer_classes:
			try:
				if verbose:
					print(f"[DEBUG] Trying {TokCls.__name__}...")
				
				tokenizer = TokCls.from_pretrained(
					model_id,
					trust_remote_code=True,
					cache_dir=cache_directory[USER],
				)
				
				if verbose:
					print(f"[SUCCESS] Loaded tokenizer using {TokCls.__name__}")
				break
			except Exception as e:
				fallback_exc = e
				if verbose:
					print(f"[DEBUG] {TokCls.__name__} failed: {e}")
				continue

		if tokenizer is None:
			if verbose:
				print("[INFO] All specific tokenizer classes failed, trying AutoTokenizer with use_fast=False...")
			try:
				tokenizer = tfs.AutoTokenizer.from_pretrained(
					model_id,
					use_fast=False,
					trust_remote_code=True,
					cache_dir=cache_directory[USER],
				)
				if verbose:
					print("[SUCCESS] Loaded tokenizer using AutoTokenizer with use_fast=False")
			except Exception as final_exc:
				raise RuntimeError(
					f"Failed to load tokenizer for '{model_id}'. "
					f"AutoTokenizer error: {exc}. "
					f"Fallback errors: {fallback_exc}. "
					f"Final attempt error: {final_exc}"
				) from final_exc

	if tokenizer.pad_token is None:
		tokenizer.pad_token = tokenizer.eos_token
		tokenizer.pad_token_id = tokenizer.eos_token_id
	
	if hasattr(tokenizer, "padding_side") and tokenizer.padding_side is not None:
		tokenizer.padding_side = "left"

	if verbose:
		print(f"[TOKENIZER] {tokenizer.__class__.__name__}")
		print(f"   • vocab size        : {tokenizer.vocab_size:>20,}")
		print(f"   • padding side      : {tokenizer.padding_side:>20}")
		print()
	
	def get_estimated_gb_size(model_id: str) -> float:
		try:
			info = huggingface_hub.model_info(model_id, token=hf_tk, files_metadata=True)
		except Exception as e:
			raise ValueError(f"Failed to fetch model info for {model_id}: {e}")

		print(type(info))
		print(info)

		disk_bytes = 0
		param_count = None

		# 1. Sum actual file sizes (most reliable when available)
		if info.siblings:
			for s in info.siblings:
				if s.size and (s.rfilename.endswith(".safetensors") or s.rfilename.endswith(".bin")):
					disk_bytes += s.size

		# 2. Try safetensors metadata (parameter count)
		if hasattr(info, "safetensors") and info.safetensors:
			safet = info.safetensors
			if isinstance(safet, dict):
				param_count = safet.get("total")
			elif hasattr(safet, "total"):
				param_count = safet.total

		# 3. Choose best source and apply realistic multiplier
		if disk_bytes > 0:
			print(f"disk_bytes: {disk_bytes}")
			# Disk size already in target dtype → small overhead (1%) (alignment, buffers)
			est_gb = (disk_bytes * 1.01) / (1024 ** 3)

			return est_gb

		if param_count:
			print(f"param_count: {param_count}")
			# fp16/bf16 = 2 bytes/param + 18–25% overhead
			est_bytes = param_count * 2.0 * 1.22
			est_gb = est_bytes / (1024 ** 3)

			return est_gb

		raise ValueError(
			f"No usable size info for {model_id}. "
			"No file sizes, parameter count, or safetensors metadata available."
		)

	estimated_size_gb = get_estimated_gb_size(model_id)
	if verbose:
		print(f"\n[INFO] {model_id} Estimated size: {estimated_size_gb:.2f} GB (fp16)")
		
	if n_gpus > 0:
		total_vram_available = 0
		gpu_vram = []
		
		for i in range(n_gpus):
			props = torch.cuda.get_device_properties(i)
			if verbose:
				print(f"GPU {i}: {props}")
			vram_gb = props.total_memory / (1024**3)
			gpu_vram.append(vram_gb)
			total_vram_available += vram_gb
			
		# if estimated_size_gb > total_vram_available:
		# 	raise RuntimeError(f"Model {model_id} is too large to fit in available VRAM. Estimated size: {estimated_size_gb:.2f} GB, Available VRAM: {total_vram_available:.2f} GB")

		# ADAPTIVE BUFFER: Scale based on GPU size
		if gpu_vram[0] < 10:
			vram_buffer_gb = 0.7
		elif gpu_vram[0] < 20:
			vram_buffer_gb = 2.0
		else:
			vram_buffer_gb = 4.0
		if verbose:
			print(f"[INFO] VRAM buffer: {vram_buffer_gb:.2f} GB")


		# For quantization, reduce buffer further
		if use_quantization:
			vram_buffer_gb = max(0.5, vram_buffer_gb * 0.5)
			if verbose:
				print(f"[INFO] Quantization enabled - reducing VRAM buffer to {vram_buffer_gb:.1f} GB")
				
		# Adjust estimated size for quantization
		adjusted_size = estimated_size_gb
		if use_quantization:
			if quantization_bits == 8:
				adjusted_size = estimated_size_gb * 0.5
			elif quantization_bits == 4:
				adjusted_size = estimated_size_gb * 0.25
			
			if verbose:
				print(f"[INFO] Adjusted size for {quantization_bits}-bit quantization: {adjusted_size:.1f} GB")
		
		# ========== PRE-FLIGHT VRAM VALIDATION ==========
		INFERENCE_OVERHEAD_MULTIPLIER = 1.3
		required_vram = adjusted_size * INFERENCE_OVERHEAD_MULTIPLIER
		usable_vram = total_vram_available - (n_gpus * vram_buffer_gb)

		if verbose:
			print(f"\n[VRAM CHECK] Pre-flight validation:")
			print(f"\t• Estimated Model size (fp16): {adjusted_size:.2f} GB (with {INFERENCE_OVERHEAD_MULTIPLIER}x overhead): {required_vram:.2f} GB")
			print(f"\t• Available VRAM (total):      {total_vram_available:.1f} GB")
			print(f"\t• Available VRAM (usable):     {usable_vram:.1f} GB ({n_gpus}x GPU(s), {vram_buffer_gb:.1f} GB buffer per GPU)")

		# Check if model will fit
		if required_vram > usable_vram:
			print("\n" + "="*80)
			print("❌ INSUFFICIENT VRAM ERROR")
			print("="*80)
			print(f"\nModel: {model_id}")
			print(f"Estimated Model size: {adjusted_size:.1f} GB")
			print(f"Required VRAM (with overhead): {required_vram:.1f} GB")
			print(f"Available VRAM: {usable_vram:.1f} GB ({n_gpus}x GPUs)")
			print(f"\nDeficit: {required_vram - usable_vram:.1f} GB SHORT")
			print("\nSOLUTIONS:")
			
			if not use_quantization:
				print("\n1. ✅ ENABLE QUANTIZATION (Recommended):")
				print("   use_quantization=True, quantization_bits=8")
				quant8_size = estimated_size_gb * 0.5
				quant8_required = quant8_size * INFERENCE_OVERHEAD_MULTIPLIER
				quant8_fits = "✅ YES" if quant8_required < usable_vram else "❌ NO, try 4-bit"
				print(f"   → Reduces size to ~{quant8_size:.1f} GB")
				print(f"   → Required VRAM: ~{quant8_required:.1f} GB")
				print(f"   → Will fit: {quant8_fits}")
				
				print("\n2. ⚠️  ENABLE 4-BIT QUANTIZATION (More aggressive):")
				print("   use_quantization=True, quantization_bits=4")
				quant4_size = estimated_size_gb * 0.25
				quant4_required = quant4_size * INFERENCE_OVERHEAD_MULTIPLIER
				print(f"   → Reduces size to ~{quant4_size:.1f} GB")
				print(f"   → Required VRAM: ~{quant4_required:.1f} GB")
				print(f"   → Will fit: ✅ YES")
			else:
				if quantization_bits == 8:
					print("\n1. ⚠️  TRY 4-BIT QUANTIZATION:")
					print("   quantization_bits=4")
					quant4_size = estimated_size_gb * 0.25
					quant4_required = quant4_size * INFERENCE_OVERHEAD_MULTIPLIER
					print(f"   → Reduces size to ~{quant4_size:.1f} GB")
					print(f"   → Required VRAM: ~{quant4_required:.1f} GB")
				
				print("\n2. 🔄 USE LARGER GPU:")
				print("   • A100 80GB available")
				print("   • Switch to Mahti gpusmall partition")
				
				print("\n3. 📉 USE SMALLER MODEL:")
				print("   • Consider smaller model variants")
			
			print("\n" + "="*80 + "\n")
			
			raise RuntimeError(
				f"Model requires {required_vram:.2f} GB but only {usable_vram:.2f} GB available. "
				f"Enable quantization or use larger GPU."
			)

		if verbose:
			print(f"[VRAM] PASSED: Model will fit!")

		# Decision: Single GPU vs Multi GPU
		single_gpu_capacity = gpu_vram[0] - vram_buffer_gb
		is_large_model = adjusted_size >= 20
		if verbose:
			print(f"\t• Single GPU capacity: {single_gpu_capacity:.1f} GB (GPU VRAM: {gpu_vram[0]:.1f} GB - {vram_buffer_gb:.1f} GB buffer)")
			print(f"\t• is {model_id} Large? ({adjusted_size:.1f} > 20GB) : {is_large_model}")

		use_single_gpu = (
			not force_multi_gpu and
			not is_large_model and
			adjusted_size < single_gpu_capacity * 0.8 and
			(n_gpus == 1 or adjusted_size < 20)
		)

		max_memory = {}
		if use_single_gpu:
			max_memory[0] = f"{max(1, single_gpu_capacity):.0f}GB"
			strategy_desc = f"Single GPU (GPU 0, limit: {max_memory[0]})"
		else:
			# Multi-GPU distribution [Model Parallelism]
			for i in range(n_gpus):
				if gpu_vram[i] < 10:
					buffer = vram_buffer_gb if i == 0 else 0.5
				else:
					buffer = vram_buffer_gb if i == 0 else 2
				
				if use_quantization:
					buffer = buffer * 0.5
				
				max_memory[i] = f"{max(1, gpu_vram[i] - buffer):.0f}GB"
			
			total_usable = sum(float(v.replace('GB', '')) for v in max_memory.values())
			strategy_desc = f"{model_id} is too large ({adjusted_size:.2f} GB + {INFERENCE_OVERHEAD_MULTIPLIER:.1f}x overhead = {required_vram:.2f} GB) to fit in a single GPU ({single_gpu_capacity:.2f} GB) => Multi-GPU [Model Parallelism] ({n_gpus} Available GPUs, {total_usable:.0f}GB total)"
			
			if verbose:
				print(f"[INFO] Using multi-GPU strategy:")
				print(f"• Estimated model size: {estimated_size_gb:.1f} GB (fp16)")
				if use_quantization:
					print(f"• Adjusted for quantization: {adjusted_size:.1f} GB")
				print(f"• Single GPU capacity: {single_gpu_capacity:.1f} GB")
				print(f"• Total VRAM: {total_vram_available:.1f} GB")
				if force_multi_gpu:
					print(f"• Reason: force_multi_gpu=True")
	else:
		strategy_desc = "CPU (no GPUs)"
	
	if verbose:
		print(f"\n[INFO] {strategy_desc}")
		if max_memory:
			print(f"Max memory per GPU:")
			for gpu_id, limit in max_memory.items():
				print(f"\tGPU {gpu_id}: {limit}")

	# ========== Model loading kwargs ==========
	model_kwargs: Dict[str, Any] = {
		"low_cpu_mem_usage": True,
		"trust_remote_code": True,
		"cache_dir": cache_directory[USER],
		"attn_implementation": attn_impl,  # ← Flash Attention 2 support added here
		"dtype": dtype,
	}
	
	if use_quantization:
		model_kwargs["quantization_config"] = quantization_config
	
	if n_gpus > 0:
		model_kwargs["device_map"] = "auto"
		model_kwargs["max_memory"] = max_memory

	if verbose:
		model_loader_name = "AutoModelForCausalLM" if use_auto_model else model_cls.__name__
		print(f"\n[INFO] Model loading kwargs for {model_loader_name}:")
		for k, v in model_kwargs.items():
			if k == "quantization_config":
				print(f"   • {k}: {type(v).__name__}")
			elif k == "max_memory":
				print(f"   • {k}: {v}")
			else:
				print(f"   • {k}: {v}")
		print()

		if torch.cuda.is_available():
			cur = torch.cuda.current_device()
			print("[DEBUG] CUDA memory BEFORE model load")
			print(f"   • allocated : {torch.cuda.memory_allocated(cur)//(1024**2)} MiB")
			print(f"   • reserved  : {torch.cuda.memory_reserved(cur)//(1024**2)} MiB\n")

	# ========== Load Model ==========
	try:
		if use_auto_model:
			model = tfs.AutoModelForCausalLM.from_pretrained(model_id, **model_kwargs)
		else:
			model = model_cls.from_pretrained(model_id, **model_kwargs)
	except Exception as e:
		if verbose:
			print(f"[ERROR] Error loading model: {e}")
		raise e

	model.eval()

	# ========== Model Info & Verification ==========
	if verbose:
		print(f"\n[MODEL] {model_id} {model.__class__.__name__}")
		try:
			first_param = next(model.parameters())
			print(f"   • First parameter dtype: {first_param.dtype}")
			print(f"   • First parameter device: {first_param.device}")
		except StopIteration:
			pass

		total_params = sum(p.numel() for p in model.parameters())
		approx_fp16_gb = total_params * 2 / (1024 ** 3)
		approx_fp8_gb = total_params * 1 / (1024 ** 3)
		approx_fp4_gb = total_params * 0.5 / (1024 ** 3)

		print(f"   • Total parameters: {total_params:,}")
		print(f"   • Actual model size (fp16) [2 bytes per BF16 parameter]:  {approx_fp16_gb:.2f} GB")
		print(f"   • Actual model size (fp8) 	[1 byte per BF16 parameter]:   {approx_fp8_gb:.2f} GB")
		print(f"   • Actual model size (fp4)  [0.5 byte per BF16 parameter]: {approx_fp4_gb:.2f} GB")
		print(f"   • Available VRAM: {total_vram_available:.2f} GB")
		if use_quantization:
			if quantization_bits == 8:
				print(f"   • Actual model size (int8): {approx_fp8_gb:.2f} GB")
			elif quantization_bits == 4:
				print(f"   • Actual model size (int4): {approx_fp4_gb:.2f} GB")
		
		# Validate estimation
		estimation_error = abs(estimated_size_gb - approx_fp16_gb) / approx_fp16_gb * 100
		if estimation_error > 50:
			print(f"   ⚠️  WARNING: Size estimation was off by {estimation_error:.0f}%!")
			print(f"      Estimated: {estimated_size_gb:.1f} GB, Actual: {approx_fp16_gb:.1f} GB")

		if hasattr(model, "hf_device_map"):
			dm = model.hf_device_map
			
			# Check for disk offloading
			disk_layers = [k for k, v in dm.items() if v == "disk"]
			cpu_layers = [k for k, v in dm.items() if v == "cpu"]
			
			if disk_layers:
				print(f"\n{'='*70}")
				print(f"❌ CRITICAL WARNING: {len(disk_layers)} layers on DISK!")
				print(f"{'='*70}")
				print(f"This will cause 100-1000x slowdown!")
				print(f"\nSOLUTIONS:")
				print(f"  1. Use quantization: use_quantization=True, quantization_bits=8")
				print(f"  2. Force multi-GPU: force_multi_gpu=True")
				print(f"  3. Use smaller model variant")
				print(f"  4. Use 4-bit quantization for even more memory savings")
				print(f"{'='*70}\n")
			
			if cpu_layers:
				print(f"\n⚠️  WARNING: {len(cpu_layers)} layers on CPU (slower than GPU)")
			
			# Count GPU distribution
			gpu_counts = {}
			for layer_name, device in dm.items():
				if isinstance(device, int):
					gpu_counts[device] = gpu_counts.get(device, 0) + 1
			
			if gpu_counts:
				print(f"\n[INFO] GPU Distribution:")
				total_gpu_layers = sum(gpu_counts.values())
				for gpu_id in sorted(gpu_counts.keys()):
					count = gpu_counts[gpu_id]
					pct = count / total_gpu_layers * 100 if total_gpu_layers > 0 else 0
					print(f"   • GPU {gpu_id}: {count} layers ({pct:.1f}%)")
			
			# Show device map only if there are issues
			if disk_layers or cpu_layers:
				print(f"\n[INFO] Device map (showing problematic layers):")
				for k, v in dm.items():
					if v in ["disk", "cpu"]:
						print(f"   {k}: {v}")
			elif not disk_layers and not cpu_layers:
				print(f"\n✅ All layers on GPU - optimal performance!")

		if hasattr(model, 'generation_config'):
			print(f"\n[GENERATION CONFIG]")
			gen_cfg = model.generation_config
			print(f"   • max_length: {getattr(gen_cfg, 'max_length', 'N/A')}")
			print(f"   • temperature: {getattr(gen_cfg, 'temperature', 'N/A')}")
			print(f"   • top_p: {getattr(gen_cfg, 'top_p', 'N/A')}")
			print(f"   • top_k: {getattr(gen_cfg, 'top_k', 'N/A')}")
			print(f"   • do_sample: {getattr(gen_cfg, 'do_sample', 'N/A')}")
		
		print(f"[MODEL] Loading of {model_id} complete!")
		print(f"{'='*110}\n")

	return tokenizer, model

def get_vlm_based_labels_batched_parallel_response_parsing(
	model_id: str,
	device: str,
	batch_size: int,
	num_workers: int,
	max_generated_tks: int,
	max_kws: int,
	csv_file: str,
	mem_cleanup_th: int=95,
	do_dedup: bool=True,
	use_quantization: bool=False,
	verbose: bool=False,
):
	t0 = time.time()

	# ========== Check existing results ==========
	output_csv = csv_file.replace(".csv", "_vlm_keywords.csv")
	base_prompt = VLM_INSTRUCTION_TEMPLATE.format(k=max_kws)

	try:
		df = pd.read_csv(
			filepath_or_buffer=output_csv,
			on_bad_lines='skip',
			dtype=dtypes,
			low_memory=False,
			usecols = ['vlm_keywords'],
		)
		return df['vlm_keywords'].tolist()
	except Exception as e:
		print(f"<!> {e} Generating from scratch...")
	
	# ========== Load data ==========
	if verbose:
		print(f"[PREP] Loading data (col: img_path) from {csv_file}...")
	try:
		df = pd.read_csv(
			filepath_or_buffer=csv_file,
			on_bad_lines='skip',
			dtype=dtypes,
			low_memory=False,
			usecols = ['img_path'],
		)
	except Exception as e:
		raise ValueError(f"Error loading CSV file: {e}")

	image_paths = [p if isinstance(p, str) and os.path.exists(p) else None for p in df["img_path"]]
	n_total = len(image_paths)
	if verbose:
		print(f"[DATA] Loaded {type(df)} {df.shape} with {n_total} image paths from CSV ({time.time() - t0:.2f}s)")

	# ========== Prepare inputs (dedup + verification) ==========
	if do_dedup:
		uniq_map: Dict[str, int] = {}
		uniq_inputs: List[Optional[str]] = []
		orig_to_uniq: List[int] = []
		for path in image_paths:
			key = str(path) if path else "__NULL__"
			if key not in uniq_map:
				uniq_map[key] = len(uniq_inputs)
				uniq_inputs.append(path if path else None)
			orig_to_uniq.append(uniq_map[key])
	else:
		uniq_inputs = image_paths
		orig_to_uniq = list(range(n_total))
	
	if verbose:
		print(f"[INIT] Deduplication: {len(uniq_inputs)} unique images")
	results: List[Optional[List[str]]] = [None] * len(uniq_inputs)

	with ThreadPoolExecutor(max_workers=num_workers) as ex:
		verified_paths = list(
			tqdm(
				ex.map(verify, uniq_inputs), 
				total=len(uniq_inputs), 
				desc=f"parallel image verification (nw: {num_workers})"
			)
		)
	valid_indices = [i for i, v in enumerate(verified_paths) if v is not None]

	if verbose:
		print(f"[INIT] Verification: {len(valid_indices)} verified images")

	# # MEMORY INTENSIVE! (DO NOT USE)
	# valid_imgs = [Image.open(p).convert("RGB") for p in verified_paths if p is not None]
	# print(len(valid_imgs), len(valid_indices), len(verified_paths))
	# print(type(valid_imgs[0]), valid_imgs[0].size, valid_imgs[0].mode)

	# ========== Load model ==========
	processor, model = _load_vlm_(
		model_id=model_id,
		use_quantization=use_quantization,
		verbose=verbose,
	)

	# ========== Prepare generation kwargs ==========
	gen_kwargs = dict(max_new_tokens=max_generated_tks, use_cache=True)
	if hasattr(model, "generation_config"):
		gen_config = model.generation_config
		gen_kwargs["temperature"] = getattr(gen_config, "temperature", 1e-6)
		gen_kwargs["do_sample"] = getattr(gen_config, "do_sample", True)
	else:
		gen_kwargs.update(dict(temperature=1e-6, do_sample=True))
	if verbose:
		print(f"\n[GEN CONFIG] Using generation parameters:")
		for k, v in gen_kwargs.items():
			print(f"   • {k}: {v}")
	
	def _parse_batch_parallel(
		decoded_responses: List[str],
		batch_indices: List[int],
		model_id_: str,
		verbose_: bool,
	) -> Dict[int, Optional[List[str]]]:
		"""
		Parse a list of decoded VLM responses in parallel.
		Returns a mapping: {unique_index: parsed_keywords_or_None}
		"""
		out: Dict[int, Optional[List[str]]] = {}
		def _parse_one(local_idx: int) -> Tuple[int, Optional[List[str]]]:
			uniq_index = batch_indices[local_idx]
			resp = decoded_responses[local_idx]
			try:
				parsed = parse_vlm_response(
					model_id=model_id_,
					raw_response=resp,
					verbose=verbose_,
				)
				return uniq_index, parsed
			except Exception as e:
				if verbose_:
					print(f"⚠️ Parsing error for unique index {uniq_index}: {e}")
				return uniq_index, None
		if not decoded_responses:
			return out
		with ThreadPoolExecutor(max_workers=num_workers) as ex:
			futures = {ex.submit(_parse_one, i): i for i in range(len(decoded_responses))}
			for fut in as_completed(futures):
				uniq_index, parsed = fut.result()
				out[uniq_index] = parsed
		return out
	
	# ========== Process batches ==========
	def _load_(p: str) -> Optional[Image.Image]:
		try:
			with Image.open(p) as im:
				im = im.convert("RGB")
				# If already pre-resized in data collection, no need for thumbnail here
				# im.thumbnail((IMG_MAX_RES, IMG_MAX_RES))
				return im.copy()
		except Exception as e:
			print(f"Error loading image {p}: {e}")
			return None

	num_workers = min(8, num_workers)
	if verbose:
		print(f"[INIT] BATCHED PARALLEL OPTIMIZED VLM processing with {num_workers} workers")

	total_batches = math.ceil(len(valid_indices) / batch_size)
	if verbose:
		print(f"[INFO] {len(valid_indices)} valid unique images → {total_batches} batches of {batch_size}")

	for b in tqdm(range(total_batches), desc="Processing (visual) batches", ncols=120):
		batch_indices = valid_indices[b * batch_size:(b + 1) * batch_size]
		batch_paths = [verified_paths[i] for i in batch_indices]

		with ThreadPoolExecutor(max_workers=num_workers) as ex:
			batch_imgs = list(ex.map(_load_, batch_paths))
		
		valid_pairs = [
			(i, img)
			for i, img in zip(batch_indices, batch_imgs) if img is not None
		]
		
		if not valid_pairs:
			if verbose:
				print(f"\n[BATCH {b}]: No valid images in batch => skipping")
			continue
		else:
			if verbose:
				print(f"\n[BATCH {b}] contains {len(valid_pairs)} valid images.")

		# Build per-sample messages
		messages = [
			[
				{
					"role": "user",
					"content": [
						{"type": "text", "text": base_prompt},
						{"type": "image", "image": img},
					],
				}
			]
			for _, img in valid_pairs
		]
		
		try:
			# Build chat templates and process batch
			chat_texts = [
				processor.apply_chat_template(m, tokenize=False, add_generation_prompt=True)
				for m in messages
			]
			if verbose:
				print(f"\n[BATCH {b}] Chat templates built: {type(chat_texts)} {len(chat_texts)} => Processing batch inputs in {next(model.parameters()).device}...")
			inputs = processor(
				text=chat_texts,
				images=[img for _, img in valid_pairs],
				return_tensors="pt",
				padding=True,
			).to(next(model.parameters()).device)
			
			# Generate response
			if verbose:
				print(f"\n[BATCH {b}] Generating responses for {len(valid_pairs)} images [takes a while]...")
			with torch.no_grad():
				with torch.amp.autocast(
					device_type=device.type,
					enabled=torch.cuda.is_available(),
					dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
				):
					outputs = model.generate(**inputs, **gen_kwargs)
			
			decoded = processor.batch_decode(outputs, skip_special_tokens=True)
			if verbose:
				print(f"\n[BATCH {b}] Decoded responses: {type(decoded)} {len(decoded)}")

			# parallel parsing for this batch
			parsed_dict = _parse_batch_parallel(
				decoded_responses=decoded,
				batch_indices=[i for i, _ in valid_pairs],
				model_id_=model_id,
				verbose_=verbose,
			)
			for uniq_idx, parsed in parsed_dict.items():
				results[uniq_idx] = parsed
		except Exception as e_batch:
			print(f"\n[BATCH {b}]: {e_batch}\n")

			if verbose:
				print(f"Cleaning up after batch failure...")
			if torch.cuda.is_available():
				torch.cuda.empty_cache()
			gc.collect()

			if verbose:
				print(f"\tFalling back to SEQUENTIAL processing for {len(valid_pairs)} images in this batch.")
			for uniq_idx, img in tqdm(valid_pairs, desc="Processing batch images [SEQUENTIAL]", ncols=150):
				if verbose:
					print(f"\n[Fallback] Processing image {uniq_idx}: {type(img)} {img.size} {img.mode}\n")

				single_message = [
					{
						"role": "user",
						"content": [
							{"type": "text", "text": base_prompt},
							{"type": "image", "image": img},
						],
					}
				]

				try:
					chat_single = processor.apply_chat_template(
						single_message,
						tokenize=False,
						add_generation_prompt=True,
					)

					input_single = processor(
						text=[chat_single],
						images=[img],
						return_tensors="pt",
						padding=True,
					).to(next(model.parameters()).device)
					
					if verbose:
						print(f"[INPUT] Pixel: {input_single.pixel_values.shape} {input_single.pixel_values.dtype} {input_single.pixel_values.device}")

					if input_single.pixel_values.numel() == 0:
						raise ValueError(f"Pixel values of {uniq_idx} are empty: {input_single.pixel_values.shape}")

					with torch.no_grad():
						with torch.amp.autocast(
							device_type=device.type,
							enabled=torch.cuda.is_available(),
							dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
						):
							out_single = model.generate(**input_single, **gen_kwargs)

					decoded_single = processor.decode(out_single[0], skip_special_tokens=True)

					if verbose:
						print(f"\n[✅ Sequential Fallback ✅] image {uniq_idx}:\n{type(decoded_single)} {len(decoded_single)}\n")

					results[uniq_idx] = parse_vlm_response(
						model_id=model_id,
						raw_response=decoded_single,
						verbose=verbose,
					)
				except Exception as e_fallback:
					print(f"\n[❌ Sequential Fallback ❌] image {uniq_idx}:\n{e_fallback}\nNO keywords extracted.\n")
					results[uniq_idx] = None
				
				if verbose:
					print(f"\n[BATCH {b} Sequential Fallback] Deleting sequential fallback tensors for image: {uniq_idx}...")
				try:
					del single_message
				except NameError:
					pass
				try:
					del chat_single
				except NameError:
					pass
				try:
					del input_single
				except NameError:
					pass
				try:
					del out_single
				except NameError:
					pass
				try:
					del decoded_single
				except NameError:
					pass
				
				if verbose:
					print(f"\n[BATCH {b} Sequential Fallback] Clearing cache for image: {uniq_idx}...")
				
				if torch.cuda.is_available():
					torch.cuda.empty_cache()
				gc.collect()

		# Clean up batch tensors immediately after use
		if verbose: 
			print(f"\n[batch {b}] Deleting batch tensors...")
		try:
			del inputs
		except NameError:
			pass
		try:
			del outputs  
		except NameError:
			pass
		try:
			del decoded
		except NameError:
			pass
		try:
			del batch_paths
		except NameError:
			pass
		try:
			del batch_imgs
		except NameError:
			pass
		try:
			del valid_pairs
		except NameError:
			pass

		# memory management
		need_cleanup = False
		memory_consumed_percent = 0
		for device_idx in range(torch.cuda.device_count()):
			mem_total = torch.cuda.get_device_properties(device_idx).total_memory / (1024**3) 
			mem_allocated = torch.cuda.memory_allocated(device_idx) / (1024**3)
			mem_reserved = torch.cuda.memory_reserved(device_idx) / (1024**3)	
			mem_usage_pct = (mem_reserved / mem_total) * 100 if mem_total > 0 else 0
			if verbose:
				print(
					f"[MEM] Batch {b} (GPU {device_idx}): {mem_usage_pct:.2f}% usage: "
					f"{mem_allocated:.2f}GB alloc / {mem_reserved:.2f}GB reserved (Total: {mem_total:.1f}GB)"
				)
			if mem_usage_pct > mem_cleanup_th: 
				need_cleanup = True
				memory_consumed_percent += mem_usage_pct

		if need_cleanup:
			print(f"\n[WARN] High memory usage ({memory_consumed_percent:.1f}% > {mem_cleanup_th}%) => Clearing cache...")
			torch.cuda.empty_cache() # clears all GPUs
			gc.collect()

	# ========== Map back to original ordering ==========
	final = [results[i] for i in orig_to_uniq]
	out_csv = csv_file.replace(".csv", "_vlm_keywords.csv")
	df["vlm_keywords"] = final
	# Save results
	df.to_csv(out_csv, index=False)
	try:
		df.to_excel(out_csv.replace('.csv', '.xlsx'), index=False)
	except Exception as e:
		print(f"Failed to write Excel file: {e}")
	elapsed = time.time() - t0
	if verbose:
		n_ok = sum(1 for r in final if r)
		print(f"[STATS] ✅ Success {n_ok}/{len(final)}")
		print(f"[TIME] {elapsed/3600:.2f}h | avg {len(final)/elapsed:.2f}/s")
		print(f"[SAVE] Results written to: {out_csv}")
	return final

def get_vlm_based_labels_sequential_response_parsing(
	model_id: str,
	device: str,
	batch_size: int,
	num_workers: int,
	max_generated_tks: int,
	max_kws: int,
	csv_file: str,
	do_dedup: bool = True,
	mem_cleanup_th: int = 95,
	use_quantization: bool = False,
	verbose: bool = False,
):
	if verbose:
		print(f"\n{'='*100}")
		print(f"[INIT] Starting OPTIMIZED batch VLM processing")
		print(f"[INIT] Model: {model_id}")
		print(f"[INIT] Batch size: {batch_size}")
		print(f"[INIT] Device: {device}")
		print(f"{'='*100}\n")

	t0 = time.time()
	output_csv = csv_file.replace(".csv", "_vlm_keywords.csv")
	base_prompt = VLM_INSTRUCTION_TEMPLATE.format(k=max_kws)
	try:
		df = pd.read_csv(
			filepath_or_buffer=output_csv,
			on_bad_lines='skip',
			dtype=dtypes,
			low_memory=False,
			usecols = ['vlm_keywords'],
		)
		return df['vlm_keywords'].tolist()
	except Exception as e:
		print(f"<!> {e} Generating from scratch...")
	
	# ========== Load data ==========
	if verbose:
		print(f"[PREP] Loading data (col: img_path) from {csv_file}...")
	try:
		df = pd.read_csv(
			filepath_or_buffer=csv_file,
			on_bad_lines='skip',
			dtype=dtypes,
			low_memory=False,
			usecols = ['img_path'],
		)
	except Exception as e:
		raise ValueError(f"Error loading CSV file: {e}")

	image_paths = [p if isinstance(p, str) and os.path.exists(p) else None for p in df["img_path"]]
	n_total = len(image_paths)
	if verbose:
		print(f"[DATA] Loaded {type(df)} {df.shape} with {n_total} image paths from CSV ({time.time() - t0:.2f}s)")

	# ========== Prepare Unique Inputs (Dedup) ==========
	if do_dedup:
		uniq_map, uniq_inputs, orig_to_uniq = {}, [], []
		for path in image_paths:
			key = str(path) if path else "__NULL__"
			if key not in uniq_map:
				uniq_map[key] = len(uniq_inputs)
				uniq_inputs.append(path if path else None)
			orig_to_uniq.append(uniq_map[key])
	else:
		uniq_inputs, orig_to_uniq = image_paths, list(range(n_total))

	with ThreadPoolExecutor(max_workers=num_workers) as ex:
		verified = list(
			tqdm(
				ex.map(verify, uniq_inputs), 
				total=len(uniq_inputs), 
				desc=f"parallel image verification (nw: {num_workers})"
			)
		)
	valid_indices = [i for i, v in enumerate(verified) if v is not None]

	# ========== Load model ==========
	processor, model = _load_vlm_(
		model_id=model_id, 
		use_quantization=use_quantization, 
		verbose=verbose
	)
	# ========== Prepare generation kwargs ==========
	gen_kwargs = dict(max_new_tokens=max_generated_tks, use_cache=True,)
	# Use model’s built-in defaults unless the user overrides
	if hasattr(model, "generation_config"):
		gen_config = model.generation_config
		gen_kwargs["temperature"] = getattr(gen_config, "temperature", 1e-6)
		gen_kwargs["do_sample"] = getattr(gen_config, "do_sample", True)
	else:
		gen_kwargs.update(dict(temperature=1e-6, do_sample=True))

	if verbose:
		print(f"\n[GEN CONFIG] Using generation parameters:")
		for k, v in gen_kwargs.items():
			print(f"   • {k}: {v}")

	# ========== Process batches ==========
	total_batches = math.ceil(len(valid_indices) / batch_size)
	if verbose:
		print(f"[INFO] {len(valid_indices)} valid unique images → {total_batches} batches of {batch_size}")
	results = [None] * len(uniq_inputs)
	for b in tqdm(range(total_batches), desc="Processing (visual) batches", ncols=100):
		idxs = valid_indices[b * batch_size : (b + 1) * batch_size]
		def _load_(p):
			try:
				with Image.open(p).convert("RGB") as im:
					# im.thumbnail((IMG_MAX_RES, IMG_MAX_RES))
					return im.copy()
			except Exception:
				return None

		with ThreadPoolExecutor(max_workers=num_workers) as ex:
			imgs = list(ex.map(_load_, [verified[i] for i in idxs]))

		valid_pairs = [(i, img) for i, img in zip(idxs, imgs) if img]

		if not valid_pairs:
			if verbose:
				print(f"\n\t[batch {b}]: No valid images in batch => skipping")
			continue
		else:
			if verbose:
				print(f"\n[batch {b}]: {len(valid_pairs)} valid images in batch")

		# Build messages
		messages = [
			[
				{
					"role": "user",
					"content": [
						{"type": "text", "text": base_prompt},
						{"type": "image", "image": img},
					],
				}
			]
			for _, img in valid_pairs
		]

		if verbose:
			print(f"\n[batch {b}] Building chat templates for {len(messages)} messages...")

		try:
			# Apply chat template for each message in the batch
			chat_texts = [
				processor.apply_chat_template(m, tokenize=False, add_generation_prompt=True)
				for m in messages
			]
			if verbose:
				print(f"\n[batch {b}] Chat templates built: {type(chat_texts)} {len(chat_texts)}")

			# pass both texts [txt1, txt2, ...] & images [img1, img2, ...]
			if verbose:
				print(f"\n[batch {b}] Processing batch inputs & sending them to {next(model.parameters()).device}...")
			inputs = processor(
				text=chat_texts,
				images=[img for _, img in valid_pairs],
				return_tensors="pt",
				padding=True,
			).to(next(model.parameters()).device)

			if verbose: 
				print(f"\n[batch {b}] Generating responses for {len(valid_pairs)} images sequentially [Might take a while]...")
			with torch.no_grad():
				with torch.amp.autocast(
					device_type=device.type, 
					enabled=torch.cuda.is_available(), 
					dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
				):
					outputs = model.generate(**inputs, **gen_kwargs)

			if verbose: 
				print(f"\n[batch {b}] Decoding responses...")

			decoded = processor.batch_decode(outputs, skip_special_tokens=True)

			if verbose: 
				print(f"\n[batch {b}] Decoded responses: {type(decoded)} {len(decoded)}\n")

			for i, resp in enumerate(decoded):
				if verbose: 
					print(f"[batch {b}] response index: {i}")
				try:
					parsed = parse_vlm_response(
						model_id=model_id, 
						raw_response=resp, 
						verbose=verbose
					)
					results[idxs[i]] = parsed
				except Exception:
					results[idxs[i]] = None
		except Exception as e_batch:
			print(f"\n[BATCH {b}]: {e_batch}\n")
			# Clean up after batch failure
			if torch.cuda.is_available():
				torch.cuda.empty_cache()
			gc.collect()

			if verbose:
				print(f"\tFalling back to sequential processing for {len(valid_pairs)} images in this batch.")

			# fallback: process each image sequentially
			for idx_count, (i, img) in enumerate(tqdm(valid_pairs, desc="Processing batch images [Sequential]", ncols=100)):
				try:
					single_message = [
						{
							"role": "user",
							"content": [
								{"type": "text", "text": base_prompt},
								{"type": "image", "image": img},
							],
						}
					]
					chat = processor.apply_chat_template(
						single_message, 
						tokenize=False, 
						add_generation_prompt=True
					)
					single_inputs = processor(
						text=[chat],
						images=[img],
						return_tensors="pt",
					).to(next(model.parameters()).device)

					if single_inputs.pixel_values.numel() == 0:
						raise ValueError(f"Pixel values of {img} are empty: {single_inputs.pixel_values.shape}")

					# Generate response
					with torch.no_grad():
						with torch.amp.autocast(
							device_type=device.type, 
							enabled=torch.cuda.is_available(), 
							dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
						):
							out = model.generate(**single_inputs, **gen_kwargs)

					decoded = processor.decode(out[0], skip_special_tokens=True)
					results[i] = parse_vlm_response(model_id=model_id, raw_response=decoded)
					if verbose: 
						print(f"\n[fallback ✅] image {i}: {results[i]}")
					#  Clean up every 5 images during fallback to prevent fragmentation
					if idx_count % 5 == 0:
						if torch.cuda.is_available():
							torch.cuda.empty_cache()
						gc.collect()
				except Exception as e_fallback:
					print(f"\n[fallback ❌] image {i}:\n{e_fallback}\n")
					results[i] = None

		# Clean up batch tensors immediately after use
		if verbose: 
			print(f"\n[batch {b}] Deleting batch tensors...")
		try:
			del inputs
		except NameError:
			pass
		try:
			del outputs  
		except NameError:
			pass
		try:
			del decoded
		except NameError:
			pass
		try:
			del batch_paths
		except NameError:
			pass
		try:
			del batch_imgs
		except NameError:
			pass
		try:
			del valid_pairs
		except NameError:
			pass
		try:
			del chat_texts
		except NameError:
			pass

		# memory management
		need_cleanup = False
		memory_consumed_percent = 0
		for device_idx in range(torch.cuda.device_count()):
			mem_total = torch.cuda.get_device_properties(device_idx).total_memory / (1024**3) 
			mem_allocated = torch.cuda.memory_allocated(device_idx) / (1024**3)
			mem_reserved = torch.cuda.memory_reserved(device_idx) / (1024**3)	
			mem_usage_pct = (mem_reserved / mem_total) * 100 if mem_total > 0 else 0
			if verbose:
				print(
					f"[MEM] Batch {b} (GPU {device_idx}): {mem_usage_pct:.2f}% usage: "
					f"{mem_allocated:.2f}GB alloc / {mem_reserved:.2f}GB reserved (Total: {mem_total:.1f}GB)"
				)
			if mem_usage_pct > mem_cleanup_th: 
				need_cleanup = True
				memory_consumed_percent += mem_usage_pct

		if need_cleanup:
			print(f"\n[WARN] High memory usage ({memory_consumed_percent:.1f}% > {mem_cleanup_th}%) => Clearing cache...")
			torch.cuda.empty_cache() # clears all GPUs
			gc.collect()

	final = [results[i] for i in orig_to_uniq]
	out_csv = csv_file.replace(".csv", "_vlm_keywords.csv")
	df["vlm_keywords"] = final

	# save results to csv_& xlsx file
	df.to_csv(out_csv, index=False)
	try:
		df.to_excel(out_csv.replace('.csv', '.xlsx'), index=False)
	except Exception as e:
		print(f"Failed to write Excel file: {e}")

	elapsed = time.time() - t0
	if verbose:
		n_ok = sum(1 for r in final if r)
		print(f"[STATS] ✅ Success {n_ok}/{len(final)}")
		print(f"[TIME] {elapsed/3600:.2f}h | avg {len(final)/elapsed:.2f}/s")
		print(f"[SAVE] Results written to: {out_csv}")
	return final

###############################################################
def _load_and_verify_image(path: Optional[str]) -> Optional[Image.Image]:
	if path is None or not os.path.exists(path):
		return None
	try:
		with Image.open(path).convert("RGB") as im:
			im.load()
			return im.copy()
	except Exception:
		return None

def _prefetch_worker(
	batch_indices_list: List[List[int]],
	uniq_inputs: List[Optional[str]],
	executor: ProcessPoolExecutor,
	queue: queue.Queue,
):
	"""
	Producer function running in a background thread.
	Iterates through all batches, uses the ProcessPool to load them,
	and puts them in the queue.
	"""
	try:
		for batch_indices in batch_indices_list:
			# 1. Prepare paths for this batch
			batch_paths = [uniq_inputs[i] for i in batch_indices]
			
			# 2. Load images in parallel using the Process Pool
			# This blocks the THREAD, but the GPU (Main Thread) is working meanwhile
			loaded_images = list(executor.map(_load_and_verify_image, batch_paths))
			
			# 3. Put results in Queue (Blocking if queue is full to prevent RAM explosion)
			queue.put((batch_indices, loaded_images))
			
	except Exception as e:
		print(f"\n[PREFETCH ERROR] {e}\n")
	finally:
		queue.put(None)

def get_vlm_based_labels_synchronized(
	model_id: str,
	device: str,
	batch_size: int,
	num_workers: int,
	max_generated_tks: int,
	max_kws: int,
	csv_file: str,
	do_dedup: bool = True,
	use_quantization: bool = False,
	verbose: bool = False,
):
	output_csv = csv_file.replace(".csv", "_vlm_keywords.csv")
	
	# 1. Check Existing
	if verbose:
		print(f"[INIT] Starting PREFETCHED batch VLM processing (CPU Overlap)")
	if os.path.exists(output_csv):
		try:
			df = pd.read_csv(output_csv, on_bad_lines='skip', dtype=dtypes, low_memory=False)
			if 'vlm_keywords' in df.columns:
				return df['vlm_keywords'].tolist()
		except Exception:
			pass

	t0 = time.time()
	num_workers = min(os.cpu_count(), num_workers)

	# 2. Load Data
	if verbose:
		print(f"[DATA] Loading data from {csv_file}...")
	df = pd.read_csv(csv_file, on_bad_lines="skip", low_memory=False)
	if "img_path" not in df.columns:
		raise ValueError("CSV file must have 'img_path' column")
	image_paths = [p if isinstance(p, str) and os.path.exists(p) else None for p in df["img_path"]]
	if verbose:
		print(f"[DATA] Loaded {len(image_paths)} image paths from CSV ({time.time() - t0:.2f}s)")

	# 3. Load Model
	processor, model = _load_vlm_(model_id, use_quantization, verbose)
	
	# 4. Prepare Generation Config
	gen_kwargs = dict(max_new_tokens=max_generated_tks, use_cache=True)
	if hasattr(model, "generation_config"):
		cfg = model.generation_config
		gen_kwargs["temperature"] = getattr(cfg, "temperature", 1e-6)
		gen_kwargs["do_sample"] = getattr(cfg, "do_sample", True)
	else:
		gen_kwargs.update(dict(temperature=1e-6, do_sample=True))
	base_prompt = VLM_INSTRUCTION_TEMPLATE.format(k=max_kws)
	# 5. Deduplication
	if do_dedup:
		uniq_map: Dict[str, int] = {}
		uniq_inputs: List[Optional[str]] = []
		orig_to_uniq: List[int] = []
		for path in image_paths:
			key = str(path) if path else "__NULL__"
			if key not in uniq_map:
				uniq_map[key] = len(uniq_inputs)
				uniq_inputs.append(path)
			orig_to_uniq.append(uniq_map[key])
	else:
		uniq_inputs = image_paths
		orig_to_uniq = list(range(len(image_paths)))
	# 6. Prepare Batch Indices for Prefetching
	# We calculate slices upfront so the producer knows exactly what to load
	total_batches = math.ceil(len(uniq_inputs) / batch_size)
	batch_indices_list = [
		list(range(b * batch_size, min((b + 1) * batch_size, len(uniq_inputs))))
		for b in range(total_batches)
	]
	
	results: List[Optional[List[str]]] = [None] * len(uniq_inputs)

	# 7. Initialize Overlapping Pipeline (Producer-Consumer)
	# GPU almost never waits, and RAM usage is still minimal
	max_size = 2 # if torch.cuda.device_count()>1 else 1
	if verbose:
		print(f"[QUEUE] Initializing queue with maxsize {max_size}...")
	prefetch_queue = queue.Queue(maxsize=max_size)
	
	# Initialize Process Pool (Global Workers)
	# This stays alive throughout the entire loop
	if verbose:
		print(f"[POOL] Initializing ProcessPool with {num_workers} workers for I/O overlap...")
	
	load_executor = ProcessPoolExecutor(max_workers=num_workers)
	
	# Start Producer Thread
	producer_thread = threading.Thread(
		target=_prefetch_worker,
		args=(
			batch_indices_list, 
			uniq_inputs, 
			load_executor, 
			prefetch_queue, 
		)
	)
	producer_thread.start()

	# 8. Consumer Loop (Main Thread - GPU)
	# This loop pulls from queue. If prefetch is fast, data is ready instantly.
	if verbose:
		print("[GPU] Starting inference loop (Consumer)...")
	for b in tqdm(range(total_batches), desc="Processing (VISUAL) batches", ncols=100):
		# Block until a batch is ready
		data = prefetch_queue.get()
		if data is None:
			break # End of stream
		
		batch_indices, loaded_images = data
		
		# Filter valid images
		valid_pairs = [
			(idx, img) 
			for idx, img in zip(batch_indices, loaded_images) 
			if img is not None
		]
		
		if not valid_pairs:
			continue
		else:
			if verbose:
				print(f"\n[BATCH {b}] Processing {len(valid_pairs)} valid images...")

		# Prepare inputs
		messages = [
			[
				{
					"role": "user", 
					"content":
					[
						{
							"type": "text", 
							"text": base_prompt
						}, 
						{
							"type": "image", 
							"image": img
						}
					]
				}
			]
			for _, img in valid_pairs
		]

		try:
			chat_texts = [
				processor.apply_chat_template(m, tokenize=False, add_generation_prompt=True) 
				for m in messages
			]
			inputs = processor(
				text=chat_texts, 
				images=[img for _, img in valid_pairs], 
				return_tensors="pt", 
				padding=True
			).to(model.device)
			
			# GPU Inference
			with torch.no_grad():
				with torch.amp.autocast(
					device_type=device.type,
					enabled=torch.cuda.is_available(),
					dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
				):
					outputs = model.generate(**inputs, **gen_kwargs)
			
			decoded = processor.batch_decode(outputs, skip_special_tokens=True)

			# Parse
			for i, raw_resp in enumerate(decoded):
				uniq_idx = valid_pairs[i][0]
				try:
					results[uniq_idx] = parse_vlm_response(model_id, raw_resp, verbose=False)
				except Exception as e:
					if verbose: 
						print(f"Parse error {uniq_idx}: {e}")
					results[uniq_idx] = None
		except Exception as e:
			print(f"<!> [BATCH {b} Error(No Keywords Generated!)]\n{e}")
			torch.cuda.empty_cache()
			gc.collect()
		
		if verbose: 
			print(f"\n[BATCH {b}] Deleting tensors (if any)...")
		try:
			del inputs
		except NameError:
			pass
		try:
			del outputs  
		except NameError:
			pass
		try:
			del decoded
		except NameError:
			pass
		try:
			del messages
		except NameError:
			pass
		try:
			del chat_texts
		except NameError:
			pass
		try:
			del valid_pairs
		except NameError:
			pass

		for device_idx in range(torch.cuda.device_count()):
			mem_total = torch.cuda.get_device_properties(device_idx).total_memory / (1024**3) 
			mem_allocated = torch.cuda.memory_allocated(device_idx) / (1024**3)
			mem_reserved = torch.cuda.memory_reserved(device_idx) / (1024**3)	
			mem_usage_pct = (mem_reserved / mem_total) * 100 if mem_total > 0 else 0
			if verbose:
				print(
					f"[MEM] Batch {b} (GPU {device_idx}): {mem_usage_pct:.2f}% usage. "
					f"{mem_allocated:.2f}GB alloc / {mem_reserved:.2f}GB reserved (Total: {mem_total:.1f}GB)"
				)
			cleanup_threshold = 90
			if mem_usage_pct > cleanup_threshold: 
				print(f"[WARN] High memory usage ({mem_usage_pct:.1f}%). Clearing cache...")
				torch.cuda.empty_cache()
				gc.collect()

	producer_thread.join(timeout=30)
	if producer_thread.is_alive():
		if verbose:
			print("[WARN] Producer thread did not terminate within 30s. Forcing termination...")
		load_executor.shutdown(wait=True, cancel_futures=True)

	final = [results[i] for i in orig_to_uniq]
	df["vlm_keywords"] = final

	df.to_csv(output_csv, index=False)
	try:
		df.to_excel(output_csv.replace('.csv', '.xlsx'), index=False)
	except Exception as e:
		print(f"Failed to write Excel file: {e}")
	
	if verbose:
		print(f"[DONE] Saved results to {output_csv}")
		print(f"[TIME] Total: {time.time() - t0:.2f}s")

	return final
###############################################################

def get_llm_based_labels_opt_old(
		model_id: str,
		device: str,
		batch_size: int,
		max_generated_tks: int,
		max_kws: int,
		csv_file: str,
		do_dedup: bool=True,
		max_retries: int=2,
		use_quantization: bool=False,
		verbose: bool=False,
	) -> List[Optional[List[str]]]:

	output_csv = csv_file.replace(".csv", "_llm_keywords.csv")

	if os.path.exists(output_csv):
		if verbose: print(f"Found existing results at {output_csv}...")
		df = pd.read_csv(
			filepath_or_buffer=output_csv,
			on_bad_lines='skip',
			dtype=dtypes,
			low_memory=False,
		)
		if 'llm_keywords' in df.columns:
			if verbose: print(f"[EXISTING] Found existing LLM keywords in {output_csv}")
			return df['llm_keywords'].tolist()

	if verbose:
		print(f"\n{'='*100}")
		print(f"[INIT] Starting OPTIMIZED batch LLM processing")
		print(f"[INIT] Model: {model_id}")
		print(f"[INIT] Batch size: {batch_size}")
		print(f"[INIT] Device: {device}")
		print(f"{'='*100}\n")
	st_t = time.time()

	try:
		df = pd.read_csv(
			filepath_or_buffer=csv_file, 
			on_bad_lines='skip',
			dtype=dtypes, 
			low_memory=False,
		)
	except pd.errors.ParserError as e:
		if verbose: print(f"CSV parsing error, trying with python engine: {e}")
		df = pd.read_csv(
			filepath_or_buffer=csv_file, 
			on_bad_lines='skip',
			dtype=dtypes,
			engine='python',
		)
	if 'enriched_document_description' not in df.columns:
		raise ValueError("CSV file must have 'enriched_document_description' column")

	descriptions = df['enriched_document_description'].tolist()
	if verbose: print(f"Loaded {len(descriptions)} descriptions")

	inputs = descriptions
	if len(inputs) == 0:
		return None
	
	tokenizer, model = _load_llm_(
		model_id=model_id, 
		device=device, 
		use_quantization=use_quantization,
		verbose=verbose,
	)

	if verbose:
		valid_count = sum(1 for x in inputs if x is not None and str(x).strip() not in ("", "nan", "None"))
		null_count = len(inputs) - valid_count
		print(f"📊 Input stats: {type(inputs)} {len(inputs)} total, {valid_count} valid, {null_count} null")

	# 🔧 NULL-SAFE DEDUPLICATION
	if do_dedup:
		unique_map: Dict[str, int] = {}
		unique_inputs = []
		original_to_unique_idx = []
		for s in inputs:
			if s is None or str(s).strip() in ("", "nan", "None"):
				key = "__NULL__"
			else:
				key = str(s).strip()
			if key in unique_map:
				original_to_unique_idx.append(unique_map[key])
			else:
				idx = len(unique_inputs)
				unique_map[key] = idx
				unique_inputs.append(None if key == "__NULL__" else key)
				original_to_unique_idx.append(idx)
	else:
		unique_inputs = []
		for s in inputs:
			if s is None or str(s).strip() in ("", "nan", "None"):
				unique_inputs.append(None)
			else:
				unique_inputs.append(str(s).strip())
		original_to_unique_idx = list(range(len(unique_inputs)))
	
	unique_prompts = []
	for s in unique_inputs:
		if s is None:
			unique_prompts.append(None)
		else:
			if verbose: print(f"Generating prompt for text with len={len(s.split()):<10}max_kws={min(max_kws, len(s.split()))}")
			prompt = get_prompt(
				tokenizer=tokenizer, 
				description=s, 
				max_kws=min(max_kws, len(s.split()))
			)
			unique_prompts.append(prompt)

	unique_results: List[Optional[List[str]]] = [None] * len(unique_prompts)
	valid_indices = [i for i, p in enumerate(unique_prompts) if p is not None]

	if not valid_indices:
		if verbose: print(f" <!> No valid prompts found after deduplication => exiting")
		return None

	total_batches = math.ceil(len(valid_indices) / batch_size)

	if verbose: print(f"Processing {len(valid_indices)} unique prompts in batches of {batch_size} samples => {total_batches} batches")
	
	# Group valid indices into batches
	batches = []
	for i in range(0, len(valid_indices), batch_size):
		batch_indices = valid_indices[i:i + batch_size]
		batch_prompts = [unique_prompts[idx] for idx in batch_indices]
		batches.append((batch_indices, batch_prompts))
	
	for batch_num, (batch_indices, batch_prompts) in enumerate(tqdm(batches, desc="Processing (textual) batches", ncols=100)):
		if verbose:
			print(f"Batch [{batch_num + 1}/{total_batches}]")
		
		for attempt in range(max_retries + 1):
			if attempt > 0 and verbose:
				print(f"🔄 Retry attempt {attempt + 1}/{max_retries + 1} for batch {batch_num + 1}")

			try:
				tokenized = tokenizer(
					batch_prompts,
					return_tensors="pt",
					truncation=True,
					max_length=4096,
					padding=True,
				)
				if device != 'cpu':
					tokenized = {k: v.to(device) for k, v in tokenized.items()}

				gen_kwargs = dict(
					input_ids=tokenized.get("input_ids"),
					attention_mask=tokenized["attention_mask"],
					max_new_tokens=max_generated_tks,
					do_sample=TEMPERATURE > 0.0,
					temperature=TEMPERATURE,
					top_p=TOP_P,
					pad_token_id=tokenizer.pad_token_id,
					eos_token_id=tokenizer.eos_token_id,
				)

				# Generate response
				with torch.no_grad():
					with torch.amp.autocast(
						device_type=device.type, 
						enabled=torch.cuda.is_available(),
						dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
					):
						outputs = model.generate(**gen_kwargs)

				decoded = tokenizer.batch_decode(outputs, skip_special_tokens=True)

				if verbose:
					print(f"\nBatch[{batch_num}] decoded responses: {type(decoded)} {len(decoded)}")

				# Parse each response
				for i, text_out in enumerate(decoded):
					if verbose:
						print(f"Batch[{batch_num}/{total_batches}] response index: {i}/{len(decoded)}")
					idx = batch_indices[i]
					try:
						parsed = parse_llm_response(
							model_id=model_id,
							input_prompt=batch_prompts[i],
							raw_llm_response=text_out,
							max_kws=max_kws,
							verbose=verbose,
						)
						unique_results[idx] = parsed
					except Exception as e:
						print(f"⚠️ Parsing error for batch index {idx}: {e}")
						unique_results[idx] = None
				break  # Break retry loop on success	
			except Exception as e:
				print(f"❌ Batch {batch_num + 1} attempt {attempt + 1} failed:\n{e}")
				if attempt < max_retries:
					sleep_time = EXP_BACKOFF ** attempt
					print(f"⏳ Waiting {sleep_time}s before retry...")
					time.sleep(sleep_time)
					torch.cuda.empty_cache() if torch.cuda.is_available() else None
				else:
					print(f"💥 Batch {batch_num + 1} failed after {max_retries + 1} attempts")
					for idx in batch_indices:
						unique_results[idx] = None

		# Clean up batch tensors immediately after use
		try:
			del tokenized
		except NameError:
			pass
		try:
			del outputs  
		except NameError:
			pass
		try:
			del decoded
		except NameError:
			pass

		# Memory management - clear cache every 10 batches
		if batch_num % 25 == 0:
			torch.cuda.empty_cache()
			gc.collect()

	# 🔄 HYBRID FALLBACK: Retry failed items individually
	failed_indices = [
		i 
		for i, result in enumerate(unique_results) 
		if result is None and unique_inputs[i] is not None
	]
	
	if failed_indices and verbose:
		print(f"🔄 Retrying {len(failed_indices)} failed items individually using query_local_llm [sequential processing]...")
	
	for idx in failed_indices:
		desc = unique_inputs[idx]
		if verbose: print(f"🔄 Retrying individual item {idx}:\n{desc}")
		try:
			# Use the same model/tokenizer for individual processing
			individual_result = query_local_llm(
				model=model,
				tokenizer=tokenizer,
				text=desc,
				device=device,
				max_generated_tks=max_generated_tks,
				max_kws=min(max_kws, len(desc.split())),
				verbose=verbose,
			)
			unique_results[idx] = individual_result
			if verbose and individual_result: print(f"✅ Individual retry successful: {individual_result}")
			elif verbose: print(f"❌ Individual retry failed for item {idx}")
		except Exception as e:
			if verbose: print(f"💥 Individual retry error for item {idx}: {e}")
			unique_results[idx] = None

	# Map unique_results back to original order
	results = []
	for orig_i, uniq_idx in tqdm(enumerate(original_to_unique_idx), desc="Mapping results", ncols=150):
		results.append(unique_results[uniq_idx])
	
	# if verbose:
	# 	n_ok = sum(1 for r in results if r is not None)
	# 	n_null = sum(
	# 		1 
	# 		for i, inp in enumerate(inputs) 
	# 		if inp is None or str(inp).strip() in ("", "nan", "None")
	# 	)
	# 	n_failed = len(results) - n_ok - n_null
	# 	success_rate = (n_ok / (len(results) - n_null)) * 100 if (len(results) - n_null) > 0 else 0
		
	# 	print(
	# 		f"📊 Final results: {n_ok}/{len(results)-n_null} successful ({success_rate:.1f}%), "
	# 		f"{n_null} null inputs, {n_failed} failed"
	# 	)

	if verbose:
		stats_start = time.time()
		n_ok = 0
		n_null = 0
		
		for inp, res in zip(inputs, results):
			if res is not None:
				n_ok += 1
			if inp is None or str(inp).strip() in ("", "nan", "None"):
				n_null += 1
		
		total_results = len(results)
		valid_inputs_count = total_results - n_null
		n_failed = valid_inputs_count - n_ok
		success_rate = (n_ok / valid_inputs_count) * 100 if valid_inputs_count > 0 else 0
		
		print(
			f"[STATS] {n_ok}/{valid_inputs_count} successful ({success_rate:.1f}%) "
			f"{n_null} null inputs {n_failed} failed "
			f"Elapsed_t: {time.time() - stats_start:.2f}s"
		)

	if verbose: print(f"Cleaning up model and tokenizer...")
	del model, tokenizer
	torch.cuda.empty_cache() if torch.cuda.is_available() else None

	# save results to csv_& xlsx file
	if csv_file:
		output_csv = csv_file.replace(".csv", "_llm_keywords.csv")
		if verbose: print(f"Saving results to {output_csv}...")
		df['llm_keywords'] = results
		df.to_csv(output_csv, index=False)
		try:
			df.to_excel(output_csv.replace('.csv', '.xlsx'), index=False)
		except Exception as e:
			print(f"Failed to write Excel file: {e}")
		if verbose:
			print(f"Saved {len(results)} keywords to {output_csv} {df.shape} {list(df.columns)}")

	if verbose: print(f"Total LLM-based keyword extraction time: {time.time() - st_t:.1f} sec")

	return results

def get_multimodal_annotation_old(
		csv_file: str,
		llm_model_id: str,
		vlm_model_id: str,
		device: str,
		num_workers: int,
		llm_batch_size: int,
		vlm_batch_size: int,
		max_generated_tks: int,
		max_keywords: int,
		use_quantization: bool = False,
		verbose: bool = False,
		debug: bool = False,
	):

	df = pd.read_csv(
		filepath_or_buffer=csv_file,
		on_bad_lines='skip',
		dtype=dtypes,
		low_memory=False,
	)
	if verbose:
		print(f"FULL Dataset {type(df)} {df.shape}\n{list(df.columns)}")

	if 'img_path' not in df.columns:
		raise ValueError("CSV file must have 'img_path' column")

	if 'enriched_document_description' not in df.columns:
		raise ValueError("CSV file must have 'enriched_document_description' column")

	if verbose:
		print(f"FULL Dataset {type(df)} {df.shape}\n{list(df.columns)}")

	output_csv = csv_file.replace(".csv", "_multimodal.csv")

	# Textual-based annotation using LLMs
	if debug:
		llm_based_labels = get_llm_based_labels_debug(
			model_id=llm_model_id,
			device=device,
			csv_file=csv_file,
			batch_size=llm_batch_size,
			max_generated_tks=max_generated_tks,
			max_kws=max_keywords,
			use_quantization=use_quantization,
			verbose=verbose,
		)
	else:
		llm_based_labels = get_llm_based_labels_opt(
			model_id=llm_model_id,
			device=device,
			csv_file=csv_file,
			batch_size=llm_batch_size,
			max_generated_tks=max_generated_tks,
			max_kws=max_keywords,
			num_workers=num_workers,
			use_quantization=use_quantization,
			verbose=verbose,
		)

	if verbose:
		print(f"Extracted {len(llm_based_labels)} LLM-based {type(llm_based_labels)} labels")
		print("="*120)

	# clear memory
	torch.cuda.empty_cache()

	# Visual-based annotation using VLMs
	if debug:
		vlm_based_labels = get_vlm_based_labels_debug(
			model_id=vlm_model_id,
			device=device,
			csv_file=csv_file,
			batch_size=vlm_batch_size,
			max_kws=max_keywords,
			max_generated_tks=max_generated_tks,
			use_quantization=use_quantization,
			verbose=verbose,
		)
	else:
		vlm_based_labels = get_vlm_based_labels_opt(
			model_id=vlm_model_id,
			device=device,
			csv_file=csv_file,
			num_workers=num_workers,
			batch_size=vlm_batch_size,
			max_kws=max_keywords,
			max_generated_tks=max_generated_tks,
			use_quantization=use_quantization,
			verbose=verbose,
		)
	if verbose:
		print(f"Extracted {len(vlm_based_labels)} VLM-based {type(vlm_based_labels)} labels")

	# clear memory
	torch.cuda.empty_cache()

	# Combine textual and visual annotations
	if len(llm_based_labels) != len(vlm_based_labels):
		raise ValueError("LLM and VLM based labels must have same length")

	if verbose:
		print(f"Combining {len(llm_based_labels)} {type(llm_based_labels)} LLM- and {len(vlm_based_labels)} {type(vlm_based_labels)} VLM-based labels...")
	multimodal_labels = merge_labels(
		llm_based_labels=llm_based_labels, 
		vlm_based_labels=vlm_based_labels,
	)
	if verbose:
		print(f"Combined {len(multimodal_labels)} {type(multimodal_labels)} multimodal labels")

	# clear memory
	torch.cuda.empty_cache()

	# Apply lowercase conversion
	llm_based_labels = _post_process_(labels_list=llm_based_labels, verbose=verbose)
	vlm_based_labels = _post_process_(labels_list=vlm_based_labels, verbose=verbose)
	multimodal_labels = _post_process_(labels_list=multimodal_labels, verbose=verbose)

	df['llm_based_labels'] = llm_based_labels
	df['vlm_based_labels'] = vlm_based_labels
	df['multimodal_labels'] = multimodal_labels

	df.to_csv(output_csv, index=False)
	try:
		df.to_excel(output_csv.replace('.csv', '.xlsx'), index=False)
	except Exception as e:
		print(f"Failed to write Excel file: {e}")

	if verbose:
		print(f"Saved {type(df)} {df.shape} to {output_csv}\n{list(df.columns)}")

	perform_multilabel_eda(
		data_path=output_csv, 
		label_column='multimodal_labels'
	)

	train_df, val_df = get_multi_label_stratified_split(
		csv_file=output_csv,
		val_split_pct=0.35,
		label_col='multimodal_labels'
	)

	return multimodal_labels

def _qwen_llm_response(model_id: str, input_prompt: str, llm_response: str, max_kws: int, verbose: bool = False) -> Optional[List[str]]:
	def _extract_clean_list_content(text: str) -> Optional[str]:
		if verbose:
			print(f"Extracting clean list from text of length: {len(text)}")
		
		# Find ALL [/INST] tags and get content BETWEEN them
		inst_matches = list(re.finditer(r'\[\s*/?\s*INST\s*\]', text))
		
		if verbose:
			print(f"Found {len(inst_matches)} INST tags total")
		
		# Look for content between [/INST] tags where lists typically appear
		list_candidates = []
		
		for i in range(len(inst_matches) - 1):
				current_tag = inst_matches[i].group().strip()
				next_tag = inst_matches[i + 1].group().strip()
				
				# If we have a closing [/INST] followed by anything
				if ('[/INST]' in current_tag or '/INST' in current_tag):
						start_pos = inst_matches[i].end()
						end_pos = inst_matches[i + 1].start()
						content_between = text[start_pos:end_pos].strip()
						
						if verbose:
							print(f"Content between INST tags {i}-{i+1}: '{content_between[:100]}...'")
						
						# Look for Python-style lists with quotes (not photo titles)
						python_list_patterns = [
							r"\[\s*'[^']*'(?:\s*,\s*'[^']*')*\s*\]",  # Single quotes
							r'\[\s*"[^"]*"(?:\s*,\s*"[^"]*")*\s*\]',  # Double quotes
						]
						
						for pattern in python_list_patterns:
							list_matches = list(re.finditer(pattern, content_between))
							for match in list_matches:
								list_content = match.group(0).strip()
								# Skip example lists from rules
								if 'keyword1' in list_content or 'keyword2' in list_content or '...' in list_content:
										if verbose:
												print(f"Skipping example list: {list_content[:50]}...")
										continue
								# Skip photo titles (they don't have proper Python list formatting)
								if "'s '" in list_content or "and Photographer with" in list_content:
										continue
								
								list_candidates.append((list_content, f"INST tags {i}-{i+1}"))
		
		if verbose:
			print(f"Found {len(list_candidates)} list candidates between INST tags")
		
		if not list_candidates:
			# search the entire response but skip example lists and photo titles
			if verbose:
				print("No lists found between INST tags, searching entire response...")
			
			python_list_patterns = [
				r"\[\s*'[^']*'(?:\s*,\s*'[^']*')*\s*\]",
				r'\[\s*"[^"]*"(?:\s*,\s*"[^"]*")*\s*\]',
			]
			
			for pattern in python_list_patterns:
				all_list_matches = list(re.finditer(pattern, text))
				for match in all_list_matches:
					list_content = match.group(0).strip()
					# Skip example lists from rules
					if 'keyword1' in list_content or 'keyword2' in list_content or '...' in list_content:
						continue
					# Skip photo titles
					if "'s '" in list_content or "and Photographer with" in list_content:
						continue
							
					list_candidates.append((list_content, "entire response"))
		
		# Select the best candidate
		if list_candidates:
			# Prefer lists that come from between INST tags
			for list_str, source in list_candidates:
				if "INST tags" in source:
					if verbose:
						print(f"Selected list from {source}: {list_str}")
					return list_str
			
			# Otherwise take the first one
			best_candidate = list_candidates[0][0]
			if verbose:
				print(f"Selected first candidate: {best_candidate}")
			return best_candidate
		
		return None

	def _parse_list_safely(list_str: str) -> List[str]:
			"""Safely parse a list string, handling various formats."""
			if verbose:
					print(f"Parsing list safely: {list_str}")
			
			# Clean the string
			cleaned = list_str.strip()
			cleaned = re.sub(r'\[/?INST\]', '', cleaned)
			cleaned = re.sub(r'[“”]', '"', cleaned)
			cleaned = re.sub(r'[‘’]', "'", cleaned)
			
			# Remove any trailing garbage after the list
			if cleaned.count('[') > cleaned.count(']'):
					cleaned = cleaned[:cleaned.rfind(']') + 1] if ']' in cleaned else cleaned
			if cleaned.count('[') < cleaned.count(']'):
					cleaned = cleaned[cleaned.find('['):] if '[' in cleaned else cleaned
			
			# Try different parsing strategies
			strategies = [
					# Strategy 1: ast.literal_eval
					lambda s: ast.literal_eval(s),
					# Strategy 2: json.loads
					lambda s: json.loads(s),
					# Strategy 3: Manual parsing with quotes
					lambda s: [item.strip().strip('"\'') for item in 
										re.findall(r'[\"\'][^\"\']*[\"\']', s)],
					# Strategy 4: Manual parsing with comma separation (more robust)
					lambda s: [item.strip().strip('"\'') for item in 
										re.split(r',\s*(?=(?:[^\"\']*[\"\'][^\"\']*[\"\'])*[^\"\']*$)', s.strip('[]')) 
										if item.strip() and not item.strip().startswith('...')],
			]
			
			for i, strategy in enumerate(strategies):
					try:
							result = strategy(cleaned)
							if isinstance(result, list) and all(isinstance(item, str) for item in result) and result:
									if verbose:
											print(f"Success with strategy {i+1}: {result}")
									return result
					except Exception as e:
							if verbose:
									print(f"Strategy {i+1} failed: {e}")
							continue
			
			return []

	def _postprocess_keywords(keywords: List[str]) -> List[str]:
		"""Post‑process keywords to ensure quality and remove duplicates."""
		processed = []
		seen = set()
		for kw in keywords:
			if not kw:
				if verbose: print(f"Skipping empty keyword: <{kw}>") 
				continue
			# 1️⃣ Drop very short tokens (already in place)
			if len(kw) < 2:
				if verbose: print(f"Skipping short keyword: {kw} (len={len(kw)})") 
				continue
			# 2️⃣ Normalise whitespace
			cleaned = re.sub(r'\s+', ' ', kw.strip())
			# 3️⃣ Drop stop‑words
			if cleaned.lower() in STOPWORDS:
				if verbose: print(f"Skipping stopword: {cleaned}")
				continue
			# 4️⃣ reject anything that contains a digit OR a non‑alphabetic character
			#    (we keep letters, spaces and apostrophes only)
			# if re.search(r'[\d]', cleaned):
			# 	if verbose: print(f"Skipping numeric keyword: {cleaned}")
			# 	continue
			# if re.search(r'[^A-Za-z\'\s]', cleaned):
			# 	if verbose: print(f"Skipping non‑alpha keyword: {cleaned}")
			# 	continue
			# 5️⃣ Drop pure‑numeric strings
			# if re.fullmatch(r'\d+', cleaned):
			# 	if verbose: print(f"Skipping pure-numeric keyword: {cleaned}")
			# 	continue
			# 6️⃣ Deduplicate (case‑insensitive)
			normalized = cleaned.lower()
			if normalized in seen:
				if verbose: print(f"Skipping duplicate keyword: {cleaned}")
				continue
			seen.add(normalized)
			processed.append(cleaned)
			if len(processed) >= max_kws:
				if verbose: print(f"Reached max keywords: {processed}")
				break
		return processed
	
	# INST tag detection
	inst_tags = []
	for match in re.finditer(r'\[\s*/?\s*INST\s*\]', llm_response):
		inst_tags.append((match.group().strip(), match.start(), match.end()))
	
	if verbose:
		print(f"Found {len(inst_tags)} normalized INST tags:")
		for tag, start, end in inst_tags:
			print(f" Tag: '{tag}', position: {start}-{end}")

	# Strategy 1: Extract clean list content (main approach)
	list_content = _extract_clean_list_content(llm_response)
	
	if verbose:
		print(f"Extracted list content: {list_content}")
	
	# Strategy 2: If no clean list found, try direct extraction from content after first [/INST]
	if not list_content and inst_tags:
		if verbose:
			print("FALLBACK TO DIRECT EXTRACTION".center(100, "="))
		
		# Get content after the first [/INST] tag
		first_inst_end = inst_tags[0].end()
		response_content = llm_response[first_inst_end:].strip()
		
		if verbose:
			print(f"Content after first [/INST]: {response_content}")
		
		# Look for the first proper Python list
		python_list_patterns = [
			r"\[\s*'[^']*'(?:\s*,\s*'[^']*')*\s*\]",
			r'\[\s*"[^"]*"(?:\s*,\s*"[^"]*")*\s*\]',
		]
		
		for pattern in python_list_patterns:
			match = re.search(pattern, response_content)
			if match:
				list_content = match.group(0)
				if 'keyword1' not in list_content and 'keyword2' not in list_content:
					if verbose:
						print(f"Found list in response content: {list_content}")
					break
	if not list_content:
		if verbose:
			print("\nError: No valid list content found.")
		return None
	
	# Parse and post-process the list
	try:
		keywords_list = _parse_list_safely(list_content)
		
		if not keywords_list:
			if verbose:
				print("Error: No valid keywords found after parsing.")
			return None
		
		# Post-process to remove duplicates and ensure quality
		final_keywords = _postprocess_keywords(keywords_list)
		
		if verbose:
			print(f"Final processed keywords: {final_keywords}\n")
		
		return final_keywords if final_keywords else None		
	except Exception as e:
		if verbose:
			print(f"<!> Error parsing the list: {e}")
			print(f"Problematic string: '{list_content}'")

		return None

def _llava_vlm_(response: str, verbose: bool = False) -> Optional[list]:
		if verbose:
				print(f"\n[DEBUG] Raw VLM output:\n{response}")
		if not isinstance(response, str):
				if verbose:
						print("[ERROR] VLM output is not a string.")
				return None

		# --- Step 1: Try to locate 'ASSISTANT:' and extract the following Python list ---
		assistant_split = response.split("ASSISTANT:")
		if verbose:
				print(f"[DEBUG] Split on 'ASSISTANT:': {len(assistant_split)} parts.")
		
		# If ASSISTANT: is found, focus parsing on the answer text after it
		if len(assistant_split) > 1:
				answer_part = assistant_split[-1].strip()
				if verbose:
						print(f"[DEBUG] Text after 'ASSISTANT:': {answer_part}")
				# Try to find a list in the assistant's part
				list_matches = re.findall(r"\[[^\[\]]+\]", answer_part)
				if verbose:
						print(f"[DEBUG] Found {len(list_matches)} python-like lists after ASSISTANT.")
				if list_matches:
						list_str = list_matches[0]  # In LLaVa, usually only one list follows
						if verbose:
								print(f"[DEBUG] Extracted list: {list_str}")
						try:
								keywords = ast.literal_eval(list_str)
								if verbose:
										print(f"[DEBUG] Parsed Python list: {keywords}")
								if isinstance(keywords, list):
										result = [str(k).strip() for k in keywords if isinstance(k, str)]
										if verbose:
												print(f"[INFO] Final parsed keywords: {result}")
										return result
						except Exception as e:
								if verbose:
										print("[ERROR] ast.literal_eval failed:", e)
				# Fallback 1: extract quoted strings
				candidates = re.findall(r"'([^']+)'", answer_part)
				if verbose:
						print(f"[DEBUG] Regex candidates:", candidates)
				if candidates:
						result = [str(x).strip() for x in candidates]
						if verbose:
								print("[INFO] Final parsed fallback (quotes) keywords: ", result)
						return result
				# Fallback 2: comma splitting
				raw_split = [x.strip(" ,'\"]") for x in answer_part.split(",") if x.strip()]
				if verbose:
						print(f"[DEBUG] Comma split candidates:", raw_split)
				if len(raw_split) > 1:
						if verbose:
								print("[INFO] Final last-resort (comma) keywords:", raw_split)
						return raw_split
		
		# -- If parsing above fails --
		if verbose:
				print("[ERROR] Unable to parse any keywords from VLM output (LLaVa model).")
		return None


class AdaLoRALinear(torch.nn.Module):
    """
    AdaLoRA (Adaptive Low-Rank Adaptation) for CLIP.
    
    Parametrizes updates as Δ = P Λ Q, with pruning of Λ based on importance.
    Supports quantization for base weights (QAdaLoRA).
    
    Reference: Zhang et al., "AdaLoRA: Adaptive Budget Allocation for Parameter-Efficient Fine-Tuning" (ICLR 2023)
    
    Args:
        in_features: Input dimension
        out_features: Output dimension
        device: Device for tensors
        rank: Initial rank (overprovisioned)
        alpha: Scaling factor
        dropout: Dropout rate (unused in AdaLoRA, kept for compatibility)
        bias: Include bias
        quantized: Use quantized base weights
        quantization_bits: 4 or 8 bits
        compute_dtype: Dtype for quantized compute
    """
    def __init__(
        self,
        in_features: int,
        out_features: int,
        device: Union[str, torch.device],
        rank: int,
        alpha: float,
        dropout: float,
        bias: bool,
        quantized: bool = False,
        quantization_bits: int = 4,
        compute_dtype: torch.dtype = torch.float16,
    ):
        super().__init__()
        
        self.in_features = in_features
        self.out_features = out_features
        self.device = device
        self.initial_rank = rank
        self.current_rank = rank  # Will decrease with pruning
        self.alpha = alpha
        self.scale = alpha / rank  # Fixed to initial rank, as per paper
        self.quantized = quantized
        self.quantization_bits = quantization_bits
        self.compute_dtype = compute_dtype
        
        # Base linear layer (quantized if enabled)
        if quantized:
            if quantization_bits == 4:
                self.linear = bnb.nn.Linear4bit(
                    in_features,
                    out_features,
                    bias=bias,
                    compute_dtype=compute_dtype,
                    compress_statistics=True,
                    quant_type='nf4',
                )
            elif quantization_bits == 8:
                self.linear = bnb.nn.Linear8bitLt(
                    in_features,
                    out_features,
                    bias=bias,
                    has_fp16_weights=False,
                    threshold=6.0,
                )
            else:
                raise ValueError(f"Unsupported bits: {quantization_bits}. Use 4 or 8.")
        else:
            self.linear = torch.nn.Linear(in_features, out_features, bias=bias)
        
        # SVD components (full precision, trainable)
        self.lora_P = torch.nn.Parameter(torch.empty((out_features, rank)).normal_(mean=0, std=1))
        self.lora_Q = torch.nn.Parameter(torch.empty((rank, in_features)).normal_(mean=0, std=1))
        self.lora_lambda = torch.nn.Parameter(torch.zeros(rank))
        
        # EMA buffers for sensitivity (I) and uncertainty (U)
        self.beta1 = 0.85  # For sensitivity EMA
        self.beta2 = 0.85  # For uncertainty EMA
        self.register_buffer('sensitivity_P', torch.zeros_like(self.lora_P))
        self.register_buffer('uncertainty_P', torch.zeros_like(self.lora_P))
        self.register_buffer('sensitivity_Q', torch.zeros_like(self.lora_Q))
        self.register_buffer('uncertainty_Q', torch.zeros_like(self.lora_Q))
        self.register_buffer('sensitivity_lambda', torch.zeros_like(self.lora_lambda))
        self.register_buffer('uncertainty_lambda', torch.zeros_like(self.lora_lambda))
        
        # Freeze base
        self.linear.weight.requires_grad = False
        if bias and self.linear.bias is not None:
            self.linear.bias.requires_grad = False
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        original_output = self.linear(x)
        
        if self.current_rank > 0:
            # Compute Δx = x @ (Q.T @ diag(Λ) @ P.T) = (x @ Q.T) * Λ @ P.T
            qx = x @ self.lora_Q.T  # (batch, rank)
            lambda_qx = qx * self.lora_lambda  # Elementwise, since diag
            delta = lambda_qx @ self.lora_P.T  # (batch, out_features)
            adapted_output = original_output + self.scale * delta
        else:
            adapted_output = original_output
        
        return adapted_output
    
    def get_ortho_regularizer(self, gamma: float = 0.1) -> torch.Tensor:
        """
        Compute orthogonality regularizer (add to loss during training).
        """
        eye = torch.eye(self.initial_rank, device=self.device)
        p_ortho = torch.norm(self.lora_P.T @ self.lora_P - eye, p='fro') ** 2
        q_ortho = torch.norm(self.lora_Q @ self.lora_Q.T - eye, p='fro') ** 2
        return gamma * (p_ortho + q_ortho)
    
    def update_importance(self):
        """
        Update EMA for sensitivity and uncertainty after backward.
        Call this in training loop after loss.backward().
        """
        with torch.no_grad():
            params_buffers = [
                (self.lora_P, self.sensitivity_P, self.uncertainty_P),
                (self.lora_Q, self.sensitivity_Q, self.uncertainty_Q),
                (self.lora_lambda, self.sensitivity_lambda, self.uncertainty_lambda),
            ]
            for param, sens, unc in params_buffers:
                if param.grad is None:
                    continue
                curr_I = torch.abs(param.data * param.grad)
                sens.mul_(self.beta1).add_(curr_I, alpha=1 - self.beta1)
                diff = torch.abs(curr_I - sens)
                unc.mul_(self.beta2).add_(diff, alpha=1 - self.beta2)
    
    def get_importance_scores(self) -> torch.Tensor:
        """
        Compute group-wise importance S for each triplet i.
        Returns tensor of shape (initial_rank,) with S_i.
        """
        with torch.no_grad():
            s_lambda = self.sensitivity_lambda * self.uncertainty_lambda  # (rank,)
            s_P = (self.sensitivity_P * self.uncertainty_P).mean(dim=0)  # Mean over rows (out_features), (rank,)
            s_Q = (self.sensitivity_Q * self.uncertainty_Q).mean(dim=1)  # Mean over cols (in_features), (rank,)
            S = s_lambda + s_P + s_Q
            return S
    
    def prune(self, keep_mask: torch.Tensor):
        """
        Prune by setting λ[i] = 0 where keep_mask[i] == False.
        keep_mask: bool tensor (initial_rank,) indicating which to keep.
        Update current_rank.
        """
        with torch.no_grad():
            self.lora_lambda.data[~keep_mask] = 0
            self.current_rank = keep_mask.sum().item()
    
    def merge_weights(self) -> None:
        if self.quantized:
            raise NotImplementedError("Merging for quantized AdaLoRA not recommended.")
        
        with torch.no_grad():
            # Δ = P @ diag(Λ) @ Q
            lambda_diag = torch.diag(self.lora_lambda)
            delta = self.lora_P @ lambda_diag @ self.lora_Q
            self.linear.weight.data += self.scale * delta.T  # Since weight is (out, in), delta.T if needed
            self.lora_P.data.zero_()
            self.lora_Q.data.zero_()
            self.lora_lambda.data.zero_()
    
    def get_memory_footprint(self) -> dict:
        base_params = self.in_features * self.out_features
        adalora_params = (self.out_features * self.initial_rank) + (self.initial_rank * self.in_features) + self.initial_rank
        
        if self.quantized:
            bytes_per_param = self.quantization_bits / 8.0
            base_memory_mb = (base_params * bytes_per_param) / (1024 ** 2)
        else:
            base_memory_mb = (base_params * 4) / (1024 ** 2)
        
        adalora_memory_mb = (adalora_params * 4) / (1024 ** 2)
        
        return {
            'base_params': base_params,
            'lora_params': adalora_params,  # For consistency with other classes
            'base_memory_mb': base_memory_mb,
            'lora_memory_mb': adalora_memory_mb,
            'total_memory_mb': base_memory_mb + adalora_memory_mb,
            'quantized': self.quantized,
            'bits': self.quantization_bits if self.quantized else 32
        }

def get_adapted_clip(
    clip_model: torch.nn.Module,
    method: str,
    rank: int,
    alpha: float,
    dropout: float,
    target_text_modules: List[str] = ["in_proj", "out_proj", "c_fc", "c_proj"],
    target_vision_modules: List[str] = ["in_proj", "out_proj", "q_proj", "k_proj", "v_proj", "c_fc", "c_proj"],
    quantized: bool = False,
    quantization_bits: int = 8,
    compute_dtype: torch.dtype = torch.float16,
    verbose: bool = False,
):
    """
    Apply LoRA, DoRA, VeRA, or AdaLoRA to a CLIP model.
    
    Args:
        clip_model: Pre-trained CLIP model
        method: Adaptation method - "lora", "qlora", "dora", "qdora", "vera", "qvera", "adalora", "qadalora"
        rank: Rank of adaptation matrices
        alpha: Scaling factor for updates (not used for VeRA)
        dropout: Dropout rate for adaptation layers
        target_text_modules: Text encoder modules to adapt
        target_vision_modules: Vision encoder modules to adapt
        quantized: If True, use quantized base weights (QLoRA/QDoRA/QVeRA/QAdaLoRA)
        quantization_bits: Bits for quantization (4 or 8)
        compute_dtype: Computation dtype for quantized operations
        verbose: Print detailed information
        
    Returns:
        Modified CLIP model with selected adaptation method applied
    """
    # Validate method
    valid_methods = ["lora", "qlora", "dora", "qdora", "vera", "qvera", "adalora", "qadalora"]
    if method not in valid_methods:
        raise ValueError(f"method must be one of {valid_methods}, got '{method}'")
    
    # Determine base method and quantization
    base_method = method.replace("q", "") if "q" in method else method
    quantized = "q" in method
    
    # Select adapter class
    if base_method == "lora":
        AdapterClass = LoRALinear
        method_name = "LoRA" if not quantized else "QLoRA"
    elif base_method == "dora":
        AdapterClass = DoRALinear
        method_name = "DoRA" if not quantized else "QDoRA"
    elif base_method == "vera":
        AdapterClass = VeRALinear
        method_name = "VeRA" if not quantized else "QVeRA"
    elif base_method == "adalora":
        AdapterClass = AdaLoRALinear
        method_name = "AdaLoRA" if not quantized else "QAdaLoRA"
    else:
        raise ValueError(f"Unsupported base method: {base_method}")
    
    # Infer device from model
    device = next(clip_model.parameters()).device
    
    if verbose:
        print(f"\n[1] PEFT CONFIGURATION")
        print(f" ├─ Selected Method: {method_name}")
        print(f" ├─ Adapter Class: {AdapterClass.__name__}")
        print(f" ├─ Rank: {rank}")
        print(f" ├─ Alpha: {alpha}")
        print(f" ├─ Dropout: {dropout}")
        print(f" └─ Scaling Factor: {alpha/rank if base_method != 'vera' else 'N/A (VeRA uses trainable vectors)'}")
    
    # Check CUDA capability for quantization
    if torch.cuda.is_available():
        capability = torch.cuda.get_device_capability(device)
        if capability[0] < 8 and quantized:
            print(f" └─ Q{method_name} requires CUDA device with compute capability >= 8.0, got {capability} => Falling back to {method_name without Q}")
            quantized = False
    
    # Validate quantization settings
    if quantized:
        if quantization_bits not in [4, 8]:
            raise ValueError(f"quantization_bits must be 4 or 8, got {quantization_bits}")
        if verbose:
            print(f"├─ Q{method_name}")
            print(f" ├─ Quantization: {quantization_bits}-bit")
            print(f" ├─ Compute dtype: {compute_dtype}")
            print(f" └─ Memory savings: ~{32/quantization_bits:.1f}x for base weights")
    
    # Analyze model architecture
    if verbose:
        print(f"\n[2] MODEL ARCHITECTURE ANALYSIS")
        # Count total parameters
        total_params = sum(p.numel() for p in clip_model.parameters())
        total_trainable = sum(p.numel() for p in clip_model.parameters() if p.requires_grad)
        print(f" ├─ Total Parameters: {total_params:,}")
        print(f" ├─ Currently Trainable: {total_trainable:,}")
        print(f" ├─ Device: {device}")
        print(f" └─ Model Type: {type(clip_model).__name__}")
        
        # Analyze text encoder
        text_linear_count = 0
        text_mha_count = 0
        text_dims = set()
        for name, module in clip_model.transformer.named_modules():
            if isinstance(module, nn.Linear):
                if any(t in name.split(".")[-1] for t in target_text_modules):
                    text_linear_count += 1
                    text_dims.add((module.in_features, module.out_features))
            elif isinstance(module, nn.MultiheadAttention):
                if "in_proj" in target_text_modules:
                    text_mha_count += 1
        print(f"\n [TEXT ENCODER]")
        print(f" ├─ Target modules: {target_text_modules}")
        print(f" ├─ Linear layers to adapt: {text_linear_count}")
        print(f" ├─ MultiheadAttention layers to adapt: {text_mha_count}")
        print(f" ├─ Unique dimension pairs: {len(text_dims)}")
        if text_dims:
            print(f" ├─ Dimension ranges:")
            for in_f, out_f in sorted(text_dims):
                print(f" │ └─ ({in_f} → {out_f})")
        
        # Analyze vision encoder
        vision_linear_count = 0
        vision_mha_count = 0
        vision_dims = set()
        for name, module in clip_model.visual.named_modules():
            if isinstance(module, nn.Linear):
                if any(t in name.split(".")[-1] for t in target_vision_modules):
                    vision_linear_count += 1
                    vision_dims.add((module.in_features, module.out_features))
            elif isinstance(module, nn.MultiheadAttention):
                if "in_proj" in target_vision_modules:
                    vision_mha_count += 1
        print(f"\n [VISION ENCODER]")
        print(f" ├─ Target modules: {target_vision_modules}")
        print(f" ├─ Linear layers to adapt: {vision_linear_count}")
        print(f" ├─ MultiheadAttention layers to adapt: {vision_mha_count}")
        print(f" ├─ Unique dimension pairs: {len(vision_dims)}")
        if vision_dims:
            print(f" ├─ Dimension ranges:")
            for in_f, out_f in sorted(vision_dims):
                print(f" │ └─ ({in_f} → {out_f})")
        
        # Projection layers
        print(f"\n [PROJECTION LAYERS]")
        has_text_proj = hasattr(clip_model, "text_projection") and isinstance(clip_model.text_projection, nn.Parameter)
        has_vision_proj = hasattr(clip_model.visual, "proj") and isinstance(clip_model.visual.proj, nn.Parameter)
        if has_text_proj:
            text_proj_shape = clip_model.text_projection.shape
            print(f" ├─ Text projection: {text_proj_shape[0]} → {text_proj_shape[1]}")
        else:
            print(f" ├─ Text projection: Not found")
        if has_vision_proj:
            vision_proj_shape = clip_model.visual.proj.shape
            print(f" └─ Vision projection: {vision_proj_shape[0]} → {vision_proj_shape[1]}")
        else:
            print(f" └─ Vision projection: Not found")
        print(f"{'='*100}\n")
    
    model = copy.deepcopy(clip_model)
    replaced_modules = set()
    memory_stats = {
        'text_encoder': {'base_mb': 0, 'adapter_mb': 0, 'magnitude_mb': 0},
        'vision_encoder': {'base_mb': 0, 'adapter_mb': 0, 'magnitude_mb': 0},
        'shared_matrices_mb': 0  # For VeRA
    }
    
    def replace_linear(
        parent: nn.Module,
        child_name: str,
        module: nn.Linear,
        name_prefix: str,
        encoder_type: str  # 'text' or 'vision'
    ):
        """Replace linear layer with adapter version."""
        adapter_layer = AdapterClass(
            in_features=module.in_features,
            out_features=module.out_features,
            device=device,
            rank=rank,
            alpha=alpha,
            dropout=dropout,
            bias=module.bias is not None,
            quantized=quantized,
            quantization_bits=quantization_bits,
            compute_dtype=compute_dtype,
        )
        # Copy original weights
        if not quantized:
            # For non-quantized, direct copy
            adapter_layer.linear.weight.data.copy_(module.weight.data)
            if module.bias is not None:
                adapter_layer.linear.bias.data.copy_(module.bias.data)
        else:
            # For quantized, need to set weights before quantization happens
            with torch.no_grad():
                adapter_layer.linear.weight.data = module.weight.data.clone()
                if module.bias is not None:
                    adapter_layer.linear.bias.data = module.bias.data.clone()
        
        setattr(parent, child_name, adapter_layer)
        replaced_modules.add(f"{name_prefix}: {child_name}")
        
        # Track memory usage
        mem_info = adapter_layer.get_memory_footprint()
        encoder_key = 'text_encoder' if encoder_type == 'text' else 'vision_encoder'
        memory_stats[encoder_key]['base_mb'] += mem_info['base_memory_mb']
        if base_method == "vera":
            memory_stats[encoder_key]['adapter_mb'] += mem_info.get('vera_memory_mb', 0)
        elif base_method == "dora":
            memory_stats[encoder_key]['adapter_mb'] += mem_info.get('lora_memory_mb', 0)
            memory_stats[encoder_key]['magnitude_mb'] += mem_info.get('magnitude_memory_mb', 0)
        else:  # lora or adalora
            memory_stats[encoder_key]['adapter_mb'] += mem_info.get('lora_memory_mb', 0)
        
        if verbose:
            statement = (
                f"Replaced {name_prefix}: {child_name} "
                f"[base: {mem_info['base_memory_mb']:.2f}MB @ {mem_info['bits']}bit, "
            )
            if base_method == "vera":
                statement += f"{method_name}: {mem_info.get('vera_memory_mb', 0):.4f}MB (trainable only)]"
            elif base_method == "dora":
                statement += f"{method_name}: {mem_info.get('lora_memory_mb', 0):.2f}MB, Magnitude: {mem_info.get('magnitude_memory_mb', 0):.2f}MB]"
            else:
                statement += f"{method_name}: {mem_info.get('lora_memory_mb', 0):.2f}MB]"
            print(statement)
    
    ################################################ Encoders ###############################################
    # Text encoder
    if verbose: print("\n[TEXT ENCODER]")
    for name, module in model.transformer.named_modules():
        if isinstance(module, nn.Linear) and any(t in name.split(".")[-1] for t in target_text_modules):
            parent_name, child_name = name.rsplit(".", 1) if "." in name else ("", name)
            parent = model.transformer if parent_name == "" else model.transformer.get_submodule(parent_name)
            replace_linear(parent, child_name, module, "Text", "text")
        elif isinstance(module, nn.MultiheadAttention) and "in_proj" in target_text_modules:
            adapter_layer = AdapterClass(
                in_features=module.embed_dim,
                out_features=module.embed_dim * 3,
                device=device,
                rank=rank,
                alpha=alpha,
                dropout=dropout,
                bias=True,
                quantized=quantized,
                quantization_bits=quantization_bits,
                compute_dtype=compute_dtype,
            )
            
            with torch.no_grad():
                if not quantized:
                    adapter_layer.linear.weight.data.copy_(module.in_proj_weight.data)
                    adapter_layer.linear.bias.data.copy_(module.in_proj_bias.data)
                else:
                    adapter_layer.linear.weight.data = module.in_proj_weight.data.clone()
                    adapter_layer.linear.bias.data = module.in_proj_bias.data.clone()
            
            module.in_proj_weight = adapter_layer.linear.weight
            module.in_proj_bias = adapter_layer.linear.bias
            module.register_module(f"{base_method}_in_proj", adapter_layer)
            replaced_modules.add(f"Text: {name}.in_proj")
            
            mem_info = adapter_layer.get_memory_footprint()
            memory_stats['text_encoder']['base_mb'] += mem_info['base_memory_mb']
            if base_method == "vera":
                memory_stats['text_encoder']['adapter_mb'] += mem_info.get('vera_memory_mb', 0)
            elif base_method == "dora":
                memory_stats['text_encoder']['adapter_mb'] += mem_info.get('lora_memory_mb', 0)
                memory_stats['text_encoder']['magnitude_mb'] += mem_info.get('magnitude_memory_mb', 0)
            else:
                memory_stats['text_encoder']['adapter_mb'] += mem_info.get('lora_memory_mb', 0)
            
            if verbose:
                statement = (
                    f"Wrapped Text MultiheadAttention.{name}.in_proj "
                    f"[base: {mem_info['base_memory_mb']:.2f}MB @ {mem_info['bits']}bit, "
                )
                if base_method == "vera":
                    statement += f"{method_name}: {mem_info.get('vera_memory_mb', 0):.4f}MB (trainable only)]"
                elif base_method == "dora":
                    statement += f"{method_name}: {mem_info.get('lora_memory_mb', 0):.2f}MB, Magnitude: {mem_info.get('magnitude_memory_mb', 0):.2f}MB]"
                else:
                    statement += f"{method_name}: {mem_info.get('lora_memory_mb', 0):.2f}MB]"
                print(statement)
    
    # Vision encoder
    if verbose: print("\n[VISION ENCODER]")
    for name, module in model.visual.named_modules():
        if isinstance(module, nn.Linear) and any(t in name.split(".")[-1] for t in target_vision_modules):
            parent_name, child_name = name.rsplit(".", 1) if "." in name else ("", name)
            parent = model.visual if parent_name == "" else model.visual.get_submodule(parent_name)
            replace_linear(parent, child_name, module, "Vision", "vision")
        elif isinstance(module, nn.MultiheadAttention) and "in_proj" in target_vision_modules:
            adapter_layer = AdapterClass(
                in_features=module.embed_dim,
                out_features=module.embed_dim * 3,
                device=device,
                rank=rank,
                alpha=alpha,
                dropout=dropout,
                bias=True,
                quantized=quantized,
                quantization_bits=quantization_bits,
                compute_dtype=compute_dtype,
            )
            
            with torch.no_grad():
                if not quantized:
                    adapter_layer.linear.weight.data.copy_(module.in_proj_weight.data)
                    adapter_layer.linear.bias.data.copy_(module.in_proj_bias.data)
                else:
                    adapter_layer.linear.weight.data = module.in_proj_weight.data.clone()
                    adapter_layer.linear.bias.data = module.in_proj_bias.data.clone()
            
            module.in_proj_weight = adapter_layer.linear.weight
            module.in_proj_bias = adapter_layer.linear.bias
            module.register_module(f"{base_method}_in_proj", adapter_layer)
            replaced_modules.add(f"Vision: {name}.in_proj")
            
            mem_info = adapter_layer.get_memory_footprint()
            memory_stats['vision_encoder']['base_mb'] += mem_info['base_memory_mb']
            if base_method == "vera":
                memory_stats['vision_encoder']['adapter_mb'] += mem_info.get('vera_memory_mb', 0)
            elif base_method == "dora":
                memory_stats['vision_encoder']['adapter_mb'] += mem_info.get('lora_memory_mb', 0)
                memory_stats['vision_encoder']['magnitude_mb'] += mem_info.get('magnitude_memory_mb', 0)
            else:
                memory_stats['vision_encoder']['adapter_mb'] += mem_info.get('lora_memory_mb', 0)
            
            if verbose:
                statement = (
                    f"Wrapped Vision MultiheadAttention.{name}.in_proj "
                    f"[base: {mem_info['base_memory_mb']:.2f}MB @ {mem_info['bits']}bit, "
                )
                if base_method == "vera":
                    statement += f"{method_name}: {mem_info.get('vera_memory_mb', 0):.4f}MB (trainable only)]"
                elif base_method == "dora":
                    statement += f"{method_name}: {mem_info.get('lora_memory_mb', 0):.2f}MB, Magnitude: {mem_info.get('magnitude_memory_mb', 0):.2f}MB]"
                else:
                    statement += f"{method_name}: {mem_info.get('lora_memory_mb', 0):.2f}MB]"
                print(statement)
    
    ############################################## Projections ##############################################
    # Text projection
    if verbose: print("\n[TEXT PROJ]")
    if hasattr(model, "text_projection") and isinstance(model.text_projection, nn.Parameter):
        in_dim = model.text_projection.size(0)
        out_dim = model.text_projection.size(1)
        adapter_text_proj = AdapterClass(
            in_features=in_dim,
            out_features=out_dim,
            device=device,
            rank=rank,
            alpha=alpha,
            dropout=dropout,
            bias=False,
            quantized=quantized,
            quantization_bits=quantization_bits,
            compute_dtype=compute_dtype,
        )
        
        with torch.no_grad():
            if not quantized:
                adapter_text_proj.linear.weight.data.copy_(model.text_projection.t().data)
            else:
                adapter_text_proj.linear.weight.data = model.text_projection.t().data.clone()
        
        setattr(model, f"{base_method}_text_projection", adapter_text_proj)
        
        def encode_text(self, text):
            x = self.token_embedding(text).type(self.dtype)
            x = x + self.positional_embedding.type(self.dtype)
            x = x.permute(1, 0, 2)
            x = self.transformer(x)
            x = x.permute(1, 0, 2)
            x = self.ln_final(x)
            x = x[torch.arange(x.shape[0]), text.argmax(dim=-1)]
            return getattr(self, f"{base_method}_text_projection")(x)
        
        model.encode_text = encode_text.__get__(model, type(model))
        replaced_modules.add("Text: text_projection")
        
        mem_info = adapter_text_proj.get_memory_footprint()
        memory_stats['text_encoder']['base_mb'] += mem_info['base_memory_mb']
        if base_method == "vera":
            memory_stats['text_encoder']['adapter_mb'] += mem_info.get('vera_memory_mb', 0)
        elif base_method == "dora":
            memory_stats['text_encoder']['adapter_mb'] += mem_info.get('lora_memory_mb', 0)
            memory_stats['text_encoder']['magnitude_mb'] += mem_info.get('magnitude_memory_mb', 0)
        else:
            memory_stats['text_encoder']['adapter_mb'] += mem_info.get('lora_memory_mb', 0)
        
        if verbose:
            statement = (
                f"Wrapped text_projection "
                f"[base: {mem_info['base_memory_mb']:.2f}MB @ {mem_info['bits']}bit, "
            )
            if base_method == "vera":
                statement += f"{method_name}: {mem_info.get('vera_memory_mb', 0):.4f}MB (trainable only)]"
            elif base_method == "dora":
                statement += f"{method_name}: {mem_info.get('lora_memory_mb', 0):.2f}MB, Magnitude: {mem_info.get('magnitude_memory_mb', 0):.2f}MB]"
            else:
                statement += f"{method_name}: {mem_info.get('lora_memory_mb', 0):.2f}MB]"
            print(statement)
    
    # Visual projection (ViT)
    if verbose: print("\n[VISION PROJ]")
    if hasattr(model.visual, "proj") and isinstance(model.visual.proj, nn.Parameter):
        in_dim = model.visual.proj.size(0)
        out_dim = model.visual.proj.size(1)
        adapter_visual_proj = AdapterClass(
            in_features=in_dim,
            out_features=out_dim,
            device=device,
            rank=rank,
            alpha=alpha,
            dropout=dropout,
            bias=False,
            quantized=quantized,
            quantization_bits=quantization_bits,
            compute_dtype=compute_dtype,
        )
        
        with torch.no_grad():
            if not quantized:
                adapter_visual_proj.linear.weight.data.copy_(model.visual.proj.t().data)
            else:
                adapter_visual_proj.linear.weight.data = model.visual.proj.t().data.clone()
        
        setattr(model.visual, f"{base_method}_proj", adapter_visual_proj)
        
        def vit_forward(self, x: torch.Tensor):
            x = self.conv1(x)
            x = x.reshape(x.shape[0], x.shape[1], -1)
            x = x.permute(0, 2, 1)
            cls = self.class_embedding.to(x.dtype) + torch.zeros(
                x.shape[0], 1, x.shape[-1], dtype=x.dtype, device=x.device
            )
            x = torch.cat([cls, x], dim=1)
            x = x + self.positional_embedding.to(x.dtype)
            x = self.dropout(x)
            x = self.ln_pre(x)
            x = x.permute(1, 0, 2)
            x = self.transformer(x)
            x = x.permute(1, 0, 2)
            x = self.ln_post(x[:, 0, :])
            x = getattr(self, f"{base_method}_proj")(x)
            return x
        
        model.visual.forward = vit_forward.__get__(model.visual, type(model.visual))
        replaced_modules.add("Vision: transformer.proj")
        
        mem_info = adapter_visual_proj.get_memory_footprint()
        memory_stats['vision_encoder']['base_mb'] += mem_info['base_memory_mb']
        if base_method == "vera":
            memory_stats['vision_encoder']['adapter_mb'] += mem_info.get('vera_memory_mb', 0)
        elif base_method == "dora":
            memory_stats['vision_encoder']['adapter_mb'] += mem_info.get('lora_memory_mb', 0)
            memory_stats['vision_encoder']['magnitude_mb'] += mem_info.get('magnitude_memory_mb', 0)
        else:
            memory_stats['vision_encoder']['adapter_mb'] += mem_info.get('lora_memory_mb', 0)
        
        if verbose:
            statement = (
                f"Wrapped visual.proj "
                f"[base: {mem_info['base_memory_mb']:.2f}MB @ {mem_info['bits']}bit, "
            )
            if base_method == "vera":
                statement += f"{method_name}: {mem_info.get('vera_memory_mb', 0):.4f}MB (trainable only)]"
            elif base_method == "dora":
                statement += f"{method_name}: {mem_info.get('lora_memory_mb', 0):.2f}MB, Magnitude: {mem_info.get('magnitude_memory_mb', 0):.2f}MB]"
            else:
                statement += f"{method_name}: {mem_info.get('lora_memory_mb', 0):.2f}MB]"
            print(statement)
    
    ############################################################################################################
    # Calculate shared matrix memory for VeRA (counted only once, not per-layer)
    if base_method == "vera":
        # Get actual max_dim from shared matrices
        key = (rank, device)
        if key in VeRALinear._shared_matrices:
            _, _, max_dim = VeRALinear._shared_matrices[key]
            shared_A_mb = (rank * max_dim * 4) / (1024 ** 2)
            shared_B_mb = (max_dim * rank * 4) / (1024 ** 2)
            memory_stats['shared_matrices_mb'] = shared_A_mb + shared_B_mb
    
    if verbose:
        print(f"\nApplied {method_name} to the following modules:")
        for module in sorted(replaced_modules):
            print(f" - {module}")
        
        print("\nMemory Footprint Summary:")
        if base_method == "vera":
            print(f"{'Encoder':<20} {'Base (MB)':<15} {'Trainable (MB)':<15} {'Total (MB)':<15}")
        elif base_method == "dora":
            print(f"{'Encoder':<20} {'Base (MB)':<15} {'LoRA (MB)':<15} {'Magnitude (MB)':<15} {'Total (MB)':<15}")
        else:
            print(f"{'Encoder':<20} {'Base (MB)':<15} {f'{method_name} (MB)':<15} {'Total (MB)':<15}")
        print("-"*80)
        
        for encoder, stats in memory_stats.items():
            if encoder == 'shared_matrices_mb':
                continue
            if base_method == "dora":
                total = stats['base_mb'] + stats['adapter_mb'] + stats['magnitude_mb']
                print(
                    f"{encoder:<20} {stats['base_mb']:<15.2f} {stats['adapter_mb']:<15.2f} "
                    f"{stats['magnitude_mb']:<15.2f} {total:<15.2f}"
                )
            else:
                total = stats['base_mb'] + stats['adapter_mb']
                print(f"{encoder:<20} {stats['base_mb']:<15.2f} {stats['adapter_mb']:<15.2f} {total:<15.2f}")
        
        overall_base = sum(s['base_mb'] for k, s in memory_stats.items() if k != 'shared_matrices_mb')
        overall_adapter = sum(s['adapter_mb'] for k, s in memory_stats.items() if k != 'shared_matrices_mb')
        overall_magnitude = sum(s.get('magnitude_mb', 0) for k, s in memory_stats.items() if k != 'shared_matrices_mb')
        
        if base_method == "vera":
            # Add shared matrices
            print("-"*80)
            print(f"{'Shared Matrices':<20} {'-':<15} {'-':<15} {memory_stats['shared_matrices_mb']:<15.2f}")
            overall_total = overall_base + overall_adapter + memory_stats['shared_matrices_mb']
        elif base_method == "dora":
            overall_total = overall_base + overall_adapter + overall_magnitude
        else:
            overall_total = overall_base + overall_adapter
        
        print("-"*80)
        if base_method == "dora":
            print(
                f"{'TOTAL':<20} {overall_base:<15.2f} {overall_adapter:<15.2f} "
                f"{overall_magnitude:<15.2f} {overall_total:<15.2f}"
            )
        else:
            print(f"{'TOTAL':<20} {overall_base:<15.2f} {overall_adapter:<15.2f} {overall_total:<15.2f}")
        
        if quantized:
            # Calculate memory savings
            full_precision_base = overall_base * (32 / quantization_bits)
            savings = full_precision_base - overall_base
            savings_pct = (savings / full_precision_base) * 100
            
            print("\n" + "="*80)
            print("Quantization Savings:")
            print(f"  Full precision base: {full_precision_base:.2f} MB")
            print(f"  Quantized base: {overall_base:.2f} MB")
            print(f"  Memory saved: {savings:.2f} MB ({savings_pct:.1f}%)")
        
        # Method-specific statistics
        print(f"\n{method_name} Statistics:")
        if base_method == "vera":
            print(f"\tShared frozen matrices: {memory_stats['shared_matrices_mb']} MB")
            print(f"\tTrainable scaling vectors: {overall_adapter:.4f} MB")
            print(f"\tTotal trainable: {overall_adapter:.4f} MB")
            print(f"\tFrozen base weights: {overall_base:.3f} MB")
            print(f"\tParameter reduction vs LoRA: ~{(1 - overall_adapter/(overall_adapter + overall_base))*100:.1f}%")
        elif base_method == "dora":
            print(f"\tTrainable magnitude parameters: {overall_magnitude:.4f} MB")
            print(f"\tTrainable LoRA parameters: {overall_adapter:.4f} MB")
            print(f"\tTotal trainable: {overall_adapter + overall_magnitude:.4f} MB")
            print(f"\tFrozen directional base: {overall_base:.3f} MB")
    
    # Freeze all non-adapter parameters
    for name, param in model.named_parameters():
        if base_method == "vera":
            param.requires_grad = "lambda_d" in name or "lambda_b" in name
        elif base_method == "dora":
            param.requires_grad = "lora_A" in name or "lora_B" in name or "magnitude" in name
        elif base_method == "adalora":
            param.requires_grad = "P" in name or "Q" in name or "lamb" in name
        else:  # lora
            param.requires_grad = "lora_A" in name or "lora_B" in name
    
    return model

def get_lora_clip(
		clip_model: torch.nn.Module,
		lora_rank: int,
		lora_alpha: float,
		lora_dropout: float,
		target_text_modules: List[str] = ["in_proj", "out_proj", "c_fc", "c_proj"],
		target_vision_modules: List[str] = ["in_proj", "out_proj", "q_proj", "k_proj", "v_proj", "c_fc", "c_proj"],
		quantized: bool = False,
		quantization_bits: int=8,
		compute_dtype: torch.dtype = torch.float16,
		verbose: bool = False,
	):
	"""
	Apply LoRA or QLoRA to a CLIP model.
	
	Args:
			clip_model: Pre-trained CLIP model
			lora_rank: Rank of LoRA matrices
			lora_alpha: Scaling factor for LoRA updates
			lora_dropout: Dropout rate for LoRA layers
			target_text_modules: Text encoder modules to adapt
			target_vision_modules: Vision encoder modules to adapt
			quantized: If True, use QLoRA (quantized base weights)
			quantization_bits: Bits for quantization (4 or 8)
			compute_dtype: Computation dtype for quantized operations
			verbose: Print detailed information
	
	Returns:
			Modified CLIP model with LoRA/QLoRA applied
	"""
	capability = torch.cuda.get_device_capability()
	if capability[0] < 8 and quantized:
		print(f"   └─ QLoRA requires CUDA device with compute capability >= 8.0, got {capability} => Falling back to LoRA")
		quantized = False

	# Validate quantization settings
	if quantized:
		if quantization_bits not in [4, 8]:
			raise ValueError(f"quantization_bits must be 4 or 8, got {quantization_bits}")
		if verbose:
			print(f"├─ QLoRA")
			print(f"   ├─ Quantization: {quantization_bits}-bit")
			print(f"   ├─ Compute dtype: {compute_dtype}")
			print(f"   └─ Memory savings: ~{32/quantization_bits:.1f}x for base weights")
	
	model = copy.deepcopy(clip_model)
	replaced_modules = set()
	memory_stats = {
		'text_encoder': {'base_mb': 0, 'lora_mb': 0},
		'vision_encoder': {'base_mb': 0, 'lora_mb': 0}
	}
	
	def replace_linear(
		parent: torch.nn.Module,
		child_name: str,
		module: torch.nn.Linear,
		name_prefix: str,
		encoder_type: str  # 'text' or 'vision'
	):
		"""Replace linear layer with LoRA/QLoRA version."""
		lora_layer = LoRALinear(
			in_features=module.in_features,
			out_features=module.out_features,
			rank=lora_rank,
			alpha=lora_alpha,
			dropout=lora_dropout,
			bias=module.bias is not None,
			quantized=quantized,
			quantization_bits=quantization_bits,
			compute_dtype=compute_dtype,
		)
		
		# Copy original weights
		if not quantized:
			# For non-quantized, direct copy
			lora_layer.linear.weight.data.copy_(module.weight.data)
			if module.bias is not None:
				lora_layer.linear.bias.data.copy_(module.bias.data)
		else:
			# For quantized, need to set weights before quantization happens
			with torch.no_grad():
				lora_layer.linear.weight.data = module.weight.data.clone()
				if module.bias is not None:
					lora_layer.linear.bias.data = module.bias.data.clone()
		
		setattr(parent, child_name, lora_layer)
		replaced_modules.add(f"{name_prefix}: {child_name}")
		
		# Track memory usage
		mem_info = lora_layer.get_memory_footprint()
		encoder_key = 'text_encoder' if encoder_type == 'text' else 'vision_encoder'
		memory_stats[encoder_key]['base_mb'] += mem_info['base_memory_mb']
		memory_stats[encoder_key]['lora_mb'] += mem_info['lora_memory_mb']
		
		if verbose:
			print(
				f"Replaced {name_prefix}: {child_name} "
				f"[base: {mem_info['base_memory_mb']:.2f}MB @ {mem_info['bits']}bit, "
				f"LoRA: {mem_info['lora_memory_mb']:.2f}MB]"
			)
	
	################################################ Encoders ###############################################
	
	# Text encoder
	for name, module in model.transformer.named_modules():
		if isinstance(module, nn.Linear) and any(t in name.split(".")[-1] for t in target_text_modules):
			parent_name, child_name = name.rsplit(".", 1) if "." in name else ("", name)
			parent = model.transformer if parent_name == "" else model.transformer.get_submodule(parent_name)
			replace_linear(parent, child_name, module, "Text", "text")
		elif isinstance(module, nn.MultiheadAttention) and "in_proj" in target_text_modules:
			lora_layer = LoRALinear(
				in_features=module.embed_dim,
				out_features=module.embed_dim * 3,
				rank=lora_rank,
				alpha=lora_alpha,
				dropout=lora_dropout,
				bias=True,
				quantized=quantized,
				quantization_bits=quantization_bits,
				compute_dtype=compute_dtype,
			)
			with torch.no_grad():
				if not quantized:
					lora_layer.linear.weight.data.copy_(module.in_proj_weight.data)
					lora_layer.linear.bias.data.copy_(module.in_proj_bias.data)
				else:
					lora_layer.linear.weight.data = module.in_proj_weight.data.clone()
					lora_layer.linear.bias.data = module.in_proj_bias.data.clone()
			
			module.in_proj_weight = lora_layer.linear.weight
			module.in_proj_bias = lora_layer.linear.bias
			module.register_module("lora_in_proj", lora_layer)
			replaced_modules.add(f"Text: {name}.in_proj")
			
			mem_info = lora_layer.get_memory_footprint()
			memory_stats['text_encoder']['base_mb'] += mem_info['base_memory_mb']
			memory_stats['text_encoder']['lora_mb'] += mem_info['lora_memory_mb']
			
			if verbose:
				print(
					f"Wrapped Text MultiheadAttention.{name}.in_proj "
					f"[base: {mem_info['base_memory_mb']:.2f}MB @ {mem_info['bits']}bit, "
					f"LoRA: {mem_info['lora_memory_mb']:.2f}MB]"
				)
	
	# Vision encoder
	for name, module in model.visual.named_modules():
		if isinstance(module, nn.Linear) and any(t in name.split(".")[-1] for t in target_vision_modules):
			parent_name, child_name = name.rsplit(".", 1) if "." in name else ("", name)
			parent = model.visual if parent_name == "" else model.visual.get_submodule(parent_name)
			replace_linear(parent, child_name, module, "Vision", "vision")
		elif isinstance(module, nn.MultiheadAttention) and "in_proj" in target_vision_modules:
			lora_layer = LoRALinear(
				in_features=module.embed_dim,
				out_features=module.embed_dim * 3,
				rank=lora_rank,
				alpha=lora_alpha,
				dropout=lora_dropout,
				bias=True,
				quantized=quantized,
				quantization_bits=quantization_bits,
				compute_dtype=compute_dtype,
			)
			
			with torch.no_grad():
				if not quantized:
					lora_layer.linear.weight.data.copy_(module.in_proj_weight.data)
					lora_layer.linear.bias.data.copy_(module.in_proj_bias.data)
				else:
					lora_layer.linear.weight.data = module.in_proj_weight.data.clone()
					lora_layer.linear.bias.data = module.in_proj_bias.data.clone()
			
			module.in_proj_weight = lora_layer.linear.weight
			module.in_proj_bias = lora_layer.linear.bias
			module.register_module("lora_in_proj", lora_layer)
			replaced_modules.add(f"Vision: {name}.in_proj")
			
			mem_info = lora_layer.get_memory_footprint()
			memory_stats['vision_encoder']['base_mb'] += mem_info['base_memory_mb']
			memory_stats['vision_encoder']['lora_mb'] += mem_info['lora_memory_mb']
			
			if verbose:
				print(
					f"Wrapped Vision MultiheadAttention.{name}.in_proj "
					f"[base: {mem_info['base_memory_mb']:.2f}MB @ {mem_info['bits']}bit, "
					f"LoRA: {mem_info['lora_memory_mb']:.2f}MB]"
				)
	
	############################################## Projections ##############################################
	
	# Text projection
	if hasattr(model, "text_projection") and isinstance(model.text_projection, nn.Parameter):
		in_dim = model.text_projection.size(0)
		out_dim = model.text_projection.size(1)
		lora_text_proj = LoRALinear(
			in_features=in_dim,
			out_features=out_dim,
			rank=lora_rank,
			alpha=lora_alpha,
			dropout=lora_dropout,
			bias=False,
			quantized=quantized,
			quantization_bits=quantization_bits,
			compute_dtype=compute_dtype,
		)
		
		with torch.no_grad():
			if not quantized:
				lora_text_proj.linear.weight.data.copy_(model.text_projection.t().data)
			else:
				lora_text_proj.linear.weight.data = model.text_projection.t().data.clone()
		
		model.lora_text_projection = lora_text_proj
		
		def encode_text(self, text):
			x = self.token_embedding(text).type(self.dtype)
			x = x + self.positional_embedding.type(self.dtype)
			x = x.permute(1, 0, 2)
			x = self.transformer(x)
			x = x.permute(1, 0, 2)
			x = self.ln_final(x)
			x = x[torch.arange(x.shape[0]), text.argmax(dim=-1)]
			return self.lora_text_projection(x)
		
		model.encode_text = encode_text.__get__(model, type(model))
		replaced_modules.add("Text: text_projection")
		
		mem_info = lora_text_proj.get_memory_footprint()
		memory_stats['text_encoder']['base_mb'] += mem_info['base_memory_mb']
		memory_stats['text_encoder']['lora_mb'] += mem_info['lora_memory_mb']
		
		if verbose:
			print(
				f"Wrapped text_projection "
				f"[base: {mem_info['base_memory_mb']:.2f}MB @ {mem_info['bits']}bit, "
				f"LoRA: {mem_info['lora_memory_mb']:.2f}MB]"
			)
	
	# Visual projection (ViT)
	if hasattr(model.visual, "proj") and isinstance(model.visual.proj, nn.Parameter):
		in_dim = model.visual.proj.size(0)
		out_dim = model.visual.proj.size(1)
		lora_visual_proj = LoRALinear(
			in_features=in_dim,
			out_features=out_dim,
			rank=lora_rank,
			alpha=lora_alpha,
			dropout=lora_dropout,
			bias=False,
			quantized=quantized,
			quantization_bits=quantization_bits,
			compute_dtype=compute_dtype,
		)
		
		with torch.no_grad():
			if not quantized:
				lora_visual_proj.linear.weight.data.copy_(model.visual.proj.t().data)
			else:
				lora_visual_proj.linear.weight.data = model.visual.proj.t().data.clone()
		
		model.visual.lora_proj = lora_visual_proj
		
		def vit_forward(self, x: torch.Tensor):
			x = self.conv1(x)
			x = x.reshape(x.shape[0], x.shape[1], -1)
			x = x.permute(0, 2, 1)
			cls = self.class_embedding.to(x.dtype) + torch.zeros(
				x.shape[0], 1, x.shape[-1], dtype=x.dtype, device=x.device
			)
			x = torch.cat([cls, x], dim=1)
			x = x + self.positional_embedding.to(x.dtype)
			x = self.dropout(x)
			x = self.ln_pre(x)
			x = x.permute(1, 0, 2)
			x = self.transformer(x)
			x = x.permute(1, 0, 2)
			x = self.ln_post(x[:, 0, :])
			x = self.lora_proj(x)
			return x
		
		model.visual.forward = vit_forward.__get__(model.visual, type(model.visual))
		replaced_modules.add("Vision: transformer.proj")
		
		mem_info = lora_visual_proj.get_memory_footprint()
		memory_stats['vision_encoder']['base_mb'] += mem_info['base_memory_mb']
		memory_stats['vision_encoder']['lora_mb'] += mem_info['lora_memory_mb']
		
		if verbose:
			print(
				f"Wrapped visual.proj "
				f"[base: {mem_info['base_memory_mb']:.2f}MB @ {mem_info['bits']}bit, "
				f"LoRA: {mem_info['lora_memory_mb']:.2f}MB]"
			)
	############################################################################################################
	
	if verbose:
		print("\n" + "="*80)
		print("Applied LoRA to the following modules:")
		for module in sorted(replaced_modules):
			print(f" - {module}")
		
		print("\n" + "="*80)
		print("Memory Footprint Summary:")
		print(f"{'Encoder':<20} {'Base (MB)':<15} {'LoRA (MB)':<15} {'Total (MB)':<15}")
		print("-"*80)
		
		for encoder, stats in memory_stats.items():
			total = stats['base_mb'] + stats['lora_mb']
			print(f"{encoder:<20} {stats['base_mb']:<15.2f} {stats['lora_mb']:<15.2f} {total:<15.2f}")
		
		overall_base = sum(s['base_mb'] for s in memory_stats.values())
		overall_lora = sum(s['lora_mb'] for s in memory_stats.values())
		overall_total = overall_base + overall_lora
		
		print("-"*80)
		print(f"{'TOTAL':<20} {overall_base:<15.2f} {overall_lora:<15.2f} {overall_total:<15.2f}")
		
		if quantized:
			# Calculate memory savings
			full_precision_base = overall_base * (32 / quantization_bits)
			savings = full_precision_base - overall_base
			savings_pct = (savings / full_precision_base) * 100
			
			print("\n" + "="*80)
			print("Quantization Savings:")
			print(f"  Full precision base: {full_precision_base:.2f} MB")
			print(f"  Quantized base: {overall_base:.2f} MB")
			print(f"  Memory saved: {savings:.2f} MB ({savings_pct:.1f}%)")
		print("="*80)
	
	# Freeze all non-LoRA parameters
	for name, param in model.named_parameters():
		param.requires_grad = "lora_A" in name or "lora_B" in name
	
	return model

def get_dora_clip(
		clip_model: torch.nn.Module,
		lora_rank: int,
		lora_alpha: float,
		lora_dropout: float,
		target_text_modules: list = ["in_proj", "out_proj", "c_fc", "c_proj"],
		target_vision_modules: list = ["in_proj", "out_proj", "q_proj", "k_proj", "v_proj", "c_fc", "c_proj"],
		quantized: bool=False,
		quantization_bits: int=8,
		compute_dtype: torch.dtype=torch.float16,
		verbose: bool=False,
	):
	"""
	Apply DoRA (Weight-Decomposed Low-Rank Adaptation) to a CLIP model.
	
	DoRA decomposes pre-trained weights into magnitude and direction components,
	applying LoRA updates only to the direction while learning magnitude scaling.
	
	Args:
		clip_model: Pre-trained CLIP model
		lora_rank: Rank of LoRA matrices
		lora_alpha: Scaling factor for LoRA updates
		lora_dropout: Dropout rate for LoRA layers
		target_text_modules: Text encoder modules to adapt
		target_vision_modules: Vision encoder modules to adapt
		quantized: If True, use QDoRA (quantized base weights)
		quantization_bits: Bits for quantization (4 or 8)
		compute_dtype: Computation dtype for quantized operations
		verbose: Print detailed information
	
	Returns:
		Modified CLIP model with DoRA applied
	"""
	# Check CUDA capability for quantization
	capability = torch.cuda.get_device_capability()
	if capability[0] < 8 and quantized:
		print(f"   └─ QDoRA requires CUDA device with compute capability >= 8.0, got {capability} => Falling back to DoRA")
		quantized = False
	
	# Validate quantization settings
	if quantized:
		if quantization_bits not in [4, 8]:
			raise ValueError(f"quantization_bits must be 4 or 8, got {quantization_bits}")
		if verbose:
			print(f"├─ QDoRA (Quantized DoRA)")
			print(f"   ├─ Quantization: {quantization_bits}-bit")
			print(f"   ├─ Compute dtype: {compute_dtype}")
			print(f"   └─ Memory savings: ~{32/quantization_bits:.1f}x for base weights")
	else:
		if verbose:
			print(f"├─ DoRA (Weight-Decomposed Low-Rank Adaptation)")
	
	model = copy.deepcopy(clip_model)
	replaced_modules = set()
	memory_stats = {
		'text_encoder': {'base_mb': 0, 'lora_mb': 0, 'magnitude_mb': 0},
		'vision_encoder': {'base_mb': 0, 'lora_mb': 0, 'magnitude_mb': 0}
	}
	
	def replace_linear(
		parent: torch.nn.Module,
		child_name: str,
		module: torch.nn.Linear,
		name_prefix: str,
		encoder_type: str  # 'text' or 'vision'
	):
		"""Replace linear layer with DoRA version."""
		dora_layer = DoRALinear(
			in_features=module.in_features,
			out_features=module.out_features,
			rank=lora_rank,
			alpha=lora_alpha,
			dropout=lora_dropout,
			bias=module.bias is not None,
			quantized=quantized,
			quantization_bits=quantization_bits,
			compute_dtype=compute_dtype,
		)
		
		# Copy original weights
		if not quantized:
			# For non-quantized, direct copy
			dora_layer.linear.weight.data.copy_(module.weight.data)
			if module.bias is not None:
				dora_layer.linear.bias.data.copy_(module.bias.data)
		else:
			# For quantized, need to set weights before quantization happens
			with torch.no_grad():
				dora_layer.linear.weight.data = module.weight.data.clone()
				if module.bias is not None:
					dora_layer.linear.bias.data = module.bias.data.clone()
		
		setattr(parent, child_name, dora_layer)
		replaced_modules.add(f"{name_prefix}: {child_name}")
		
		# Track memory usage
		mem_info = dora_layer.get_memory_footprint()
		encoder_key = 'text_encoder' if encoder_type == 'text' else 'vision_encoder'
		memory_stats[encoder_key]['base_mb'] += mem_info['base_memory_mb']
		memory_stats[encoder_key]['lora_mb'] += mem_info['lora_memory_mb']
		memory_stats[encoder_key]['magnitude_mb'] += mem_info['magnitude_memory_mb']
		
		if verbose:
			print(
				f"Replaced {name_prefix}: {child_name} "
				f"[base: {mem_info['base_memory_mb']:.2f}MB @ {mem_info['bits']}bit, "
				f"LoRA: {mem_info['lora_memory_mb']:.2f}MB, "
				f"Magnitude: {mem_info['magnitude_memory_mb']:.2f}MB]"
			)
	
	################################################ Encoders ###############################################
	
	# Text encoder
	for name, module in model.transformer.named_modules():
		if isinstance(module, nn.Linear) and any(t in name.split(".")[-1] for t in target_text_modules):
			parent_name, child_name = name.rsplit(".", 1) if "." in name else ("", name)
			parent = model.transformer if parent_name == "" else model.transformer.get_submodule(parent_name)
			replace_linear(parent, child_name, module, "Text", "text")
		elif isinstance(module, nn.MultiheadAttention) and "in_proj" in target_text_modules:
			dora_layer = DoRALinear(
				in_features=module.embed_dim,
				out_features=module.embed_dim * 3,
				rank=lora_rank,
				alpha=lora_alpha,
				dropout=lora_dropout,
				bias=True,
				quantized=quantized,
				quantization_bits=quantization_bits,
				compute_dtype=compute_dtype,
			)
			with torch.no_grad():
				if not quantized:
					dora_layer.linear.weight.data.copy_(module.in_proj_weight.data)
					dora_layer.linear.bias.data.copy_(module.in_proj_bias.data)
				else:
					dora_layer.linear.weight.data = module.in_proj_weight.data.clone()
					dora_layer.linear.bias.data = module.in_proj_bias.data.clone()
			
			module.in_proj_weight = dora_layer.linear.weight
			module.in_proj_bias = dora_layer.linear.bias
			module.register_module("dora_in_proj", dora_layer)
			replaced_modules.add(f"Text: {name}.in_proj")
			
			mem_info = dora_layer.get_memory_footprint()
			memory_stats['text_encoder']['base_mb'] += mem_info['base_memory_mb']
			memory_stats['text_encoder']['lora_mb'] += mem_info['lora_memory_mb']
			memory_stats['text_encoder']['magnitude_mb'] += mem_info['magnitude_memory_mb']
			
			if verbose:
				print(
					f"Wrapped Text MultiheadAttention.{name}.in_proj "
					f"[base: {mem_info['base_memory_mb']:.2f}MB @ {mem_info['bits']}bit, "
					f"LoRA: {mem_info['lora_memory_mb']:.2f}MB, "
					f"Magnitude: {mem_info['magnitude_memory_mb']:.2f}MB]"
				)
	
	# Vision encoder
	for name, module in model.visual.named_modules():
		if isinstance(module, nn.Linear) and any(t in name.split(".")[-1] for t in target_vision_modules):
			parent_name, child_name = name.rsplit(".", 1) if "." in name else ("", name)
			parent = model.visual if parent_name == "" else model.visual.get_submodule(parent_name)
			replace_linear(parent, child_name, module, "Vision", "vision")
		elif isinstance(module, nn.MultiheadAttention) and "in_proj" in target_vision_modules:
			dora_layer = DoRALinear(
				in_features=module.embed_dim,
				out_features=module.embed_dim * 3,
				rank=lora_rank,
				alpha=lora_alpha,
				dropout=lora_dropout,
				bias=True,
				quantized=quantized,
				quantization_bits=quantization_bits,
				compute_dtype=compute_dtype,
			)
			
			with torch.no_grad():
				if not quantized:
					dora_layer.linear.weight.data.copy_(module.in_proj_weight.data)
					dora_layer.linear.bias.data.copy_(module.in_proj_bias.data)
				else:
					dora_layer.linear.weight.data = module.in_proj_weight.data.clone()
					dora_layer.linear.bias.data = module.in_proj_bias.data.clone()
			
			module.in_proj_weight = dora_layer.linear.weight
			module.in_proj_bias = dora_layer.linear.bias
			module.register_module("dora_in_proj", dora_layer)
			replaced_modules.add(f"Vision: {name}.in_proj")
			
			mem_info = dora_layer.get_memory_footprint()
			memory_stats['vision_encoder']['base_mb'] += mem_info['base_memory_mb']
			memory_stats['vision_encoder']['lora_mb'] += mem_info['lora_memory_mb']
			memory_stats['vision_encoder']['magnitude_mb'] += mem_info['magnitude_memory_mb']
			
			if verbose:
				print(
					f"Wrapped Vision MultiheadAttention.{name}.in_proj "
					f"[base: {mem_info['base_memory_mb']:.2f}MB @ {mem_info['bits']}bit, "
					f"LoRA: {mem_info['lora_memory_mb']:.2f}MB, "
					f"Magnitude: {mem_info['magnitude_memory_mb']:.2f}MB]"
				)
	
	############################################## Projections ##############################################
	
	# Text projection
	if hasattr(model, "text_projection") and isinstance(model.text_projection, nn.Parameter):
		in_dim = model.text_projection.size(0)
		out_dim = model.text_projection.size(1)
		dora_text_proj = DoRALinear(
			in_features=in_dim,
			out_features=out_dim,
			rank=lora_rank,
			alpha=lora_alpha,
			dropout=lora_dropout,
			bias=False,
			quantized=quantized,
			quantization_bits=quantization_bits,
			compute_dtype=compute_dtype,
		)
		
		with torch.no_grad():
			if not quantized:
				dora_text_proj.linear.weight.data.copy_(model.text_projection.t().data)
			else:
				dora_text_proj.linear.weight.data = model.text_projection.t().data.clone()
		
		model.dora_text_projection = dora_text_proj
		
		def encode_text(self, text):
			x = self.token_embedding(text).type(self.dtype)
			x = x + self.positional_embedding.type(self.dtype)
			x = x.permute(1, 0, 2)
			x = self.transformer(x)
			x = x.permute(1, 0, 2)
			x = self.ln_final(x)
			x = x[torch.arange(x.shape[0]), text.argmax(dim=-1)]
			return self.dora_text_projection(x)
		
		model.encode_text = encode_text.__get__(model, type(model))
		replaced_modules.add("Text: text_projection")
		
		mem_info = dora_text_proj.get_memory_footprint()
		memory_stats['text_encoder']['base_mb'] += mem_info['base_memory_mb']
		memory_stats['text_encoder']['lora_mb'] += mem_info['lora_memory_mb']
		memory_stats['text_encoder']['magnitude_mb'] += mem_info['magnitude_memory_mb']
		
		if verbose:
			print(
				f"Wrapped text_projection "
				f"[base: {mem_info['base_memory_mb']:.2f}MB @ {mem_info['bits']}bit, "
				f"LoRA: {mem_info['lora_memory_mb']:.2f}MB, "
				f"Magnitude: {mem_info['magnitude_memory_mb']:.2f}MB]"
			)
	
	# Visual projection (ViT)
	if hasattr(model.visual, "proj") and isinstance(model.visual.proj, nn.Parameter):
		in_dim = model.visual.proj.size(0)
		out_dim = model.visual.proj.size(1)
		dora_visual_proj = DoRALinear(
			in_features=in_dim,
			out_features=out_dim,
			rank=lora_rank,
			alpha=lora_alpha,
			dropout=lora_dropout,
			bias=False,
			quantized=quantized,
			quantization_bits=quantization_bits,
			compute_dtype=compute_dtype,
		)
		
		with torch.no_grad():
			if not quantized:
				dora_visual_proj.linear.weight.data.copy_(model.visual.proj.t().data)
			else:
				dora_visual_proj.linear.weight.data = model.visual.proj.t().data.clone()
		
		model.visual.dora_proj = dora_visual_proj
		
		def vit_forward(self, x: torch.Tensor):
			x = self.conv1(x)
			x = x.reshape(x.shape[0], x.shape[1], -1)
			x = x.permute(0, 2, 1)
			cls = self.class_embedding.to(x.dtype) + torch.zeros(
				x.shape[0], 1, x.shape[-1], dtype=x.dtype, device=x.device
			)
			x = torch.cat([cls, x], dim=1)
			x = x + self.positional_embedding.to(x.dtype)
			x = self.dropout(x)
			x = self.ln_pre(x)
			x = x.permute(1, 0, 2)
			x = self.transformer(x)
			x = x.permute(1, 0, 2)
			x = self.ln_post(x[:, 0, :])
			x = self.dora_proj(x)
			return x
		
		model.visual.forward = vit_forward.__get__(model.visual, type(model.visual))
		replaced_modules.add("Vision: transformer.proj")
		
		mem_info = dora_visual_proj.get_memory_footprint()
		memory_stats['vision_encoder']['base_mb'] += mem_info['base_memory_mb']
		memory_stats['vision_encoder']['lora_mb'] += mem_info['lora_memory_mb']
		memory_stats['vision_encoder']['magnitude_mb'] += mem_info['magnitude_memory_mb']
		
		if verbose:
			print(
				f"Wrapped visual.proj "
				f"[base: {mem_info['base_memory_mb']:.2f}MB @ {mem_info['bits']}bit, "
				f"LoRA: {mem_info['lora_memory_mb']:.2f}MB, "
				f"Magnitude: {mem_info['magnitude_memory_mb']:.2f}MB]"
			)
	
	############################################################################################################
	
	if verbose:
		print("\n" + "="*80)
		print("Applied DoRA to the following modules:")
		for module in sorted(replaced_modules):
			print(f" - {module}")
		
		print("\n" + "="*80)
		print("Memory Footprint Summary:")
		print(f"{'Encoder':<20} {'Base (MB)':<15} {'LoRA (MB)':<15} {'Magnitude (MB)':<15} {'Total (MB)':<15}")
		print("-"*80)
		
		for encoder, stats in memory_stats.items():
			total = stats['base_mb'] + stats['lora_mb'] + stats['magnitude_mb']
			print(
				f"{encoder:<20} {stats['base_mb']:<15.2f} {stats['lora_mb']:<15.2f} "
				f"{stats['magnitude_mb']:<15.2f} {total:<15.2f}"
			)
		
		overall_base = sum(s['base_mb'] for s in memory_stats.values())
		overall_lora = sum(s['lora_mb'] for s in memory_stats.values())
		overall_magnitude = sum(s['magnitude_mb'] for s in memory_stats.values())
		overall_total = overall_base + overall_lora + overall_magnitude
		
		print("-"*80)
		print(
			f"{'TOTAL':<20} {overall_base:<15.2f} {overall_lora:<15.2f} "
			f"{overall_magnitude:<15.2f} {overall_total:<15.2f}"
		)
		
		if quantized:
			# Calculate memory savings
			full_precision_base = overall_base * (32 / quantization_bits)
			savings = full_precision_base - overall_base
			savings_pct = (savings / full_precision_base) * 100
			
			print("\n" + "="*80)
			print("Quantization Savings:")
			print(f"  Full precision base: {full_precision_base:.2f} MB")
			print(f"  Quantized base: {overall_base:.2f} MB")
			print(f"  Memory saved: {savings:.2f} MB ({savings_pct:.1f}%)")
		
		# DoRA-specific statistics
		print("\n" + "="*80)
		print("DoRA-Specific Statistics:")
		print(f"  Trainable magnitude parameters: {overall_magnitude:.2f} MB")
		print(f"  Trainable LoRA parameters: {overall_lora:.2f} MB")
		print(f"  Total trainable: {overall_lora + overall_magnitude:.2f} MB")
		print(f"  Frozen directional base: {overall_base:.2f} MB")
		print("="*80)
	
	# Freeze all non-DoRA parameters (only LoRA and magnitude are trainable)
	for name, param in model.named_parameters():
		param.requires_grad = "lora_A" in name or "lora_B" in name or "magnitude" in name
	
	return model

def get_adapted_clip(
	clip_model: torch.nn.Module,
	method: str,
	rank: int,
	alpha: float,
	dropout: float,
	target_text_modules: List[str]=["in_proj", "out_proj", "c_fc", "c_proj"],
	target_vision_modules: List[str]=["in_proj", "out_proj", "q_proj", "k_proj", "v_proj", "c_fc", "c_proj"],
	quantized: bool=False,
	quantization_bits: int=8,
	compute_dtype: torch.dtype=torch.float16,
	verbose: bool=False,
):
	"""
	Apply LoRA or DoRA to a CLIP model.
	
	Args:
		clip_model: Pre-trained CLIP model
		method: Adaptation method - "lora" or "dora"
		rank: Rank of adaptation matrices
		alpha: Scaling factor for updates
		dropout: Dropout rate for adaptation layers
		target_text_modules: Text encoder modules to adapt
		target_vision_modules: Vision encoder modules to adapt
		quantized: If True, use quantized base weights (QLoRA/QDoRA)
		quantization_bits: Bits for quantization (4 or 8)
		compute_dtype: Computation dtype for quantized operations
		verbose: Print detailed information
	
	Returns:
		Modified CLIP model with LoRA/DoRA applied
	"""
	
	# Validate method
	if method not in ["lora", "dora"]:
		raise ValueError(f"method must be 'lora' or 'dora', got '{method}'")
	
	# Select adapter class
	AdapterClass = DoRALinear if method == "dora" else LoRALinear
	method_name = "DoRA" if method == "dora" else "LoRA"
	
	# Check CUDA capability for quantization
	capability = torch.cuda.get_device_capability()
	if capability[0] < 8 and quantized:
		print(f"   └─ Q{method_name} requires CUDA device with compute capability >= 8.0, got {capability} => Falling back to {method_name}")
		quantized = False

	# Validate quantization settings
	if quantized:
		if quantization_bits not in [4, 8]:
			raise ValueError(f"quantization_bits must be 4 or 8, got {quantization_bits}")
		if verbose:
			print(f"├─ Q{method_name}")
			print(f"   ├─ Quantization: {quantization_bits}-bit")
			print(f"   ├─ Compute dtype: {compute_dtype}")
			print(f"   └─ Memory savings: ~{32/quantization_bits:.1f}x for base weights")
	
	model = copy.deepcopy(clip_model)
	replaced_modules = set()
	memory_stats = {
		'text_encoder': {'base_mb': 0, 'lora_mb': 0, 'magnitude_mb': 0},
		'vision_encoder': {'base_mb': 0, 'lora_mb': 0, 'magnitude_mb': 0}
	}
	
	def replace_linear(
		parent: torch.nn.Module,
		child_name: str,
		module: torch.nn.Linear,
		name_prefix: str,
		encoder_type: str  # 'text' or 'vision'
	):
		"""Replace linear layer with LoRA/DoRA version."""
		adapter_layer = AdapterClass(
			in_features=module.in_features,
			out_features=module.out_features,
			rank=rank,
			alpha=alpha,
			dropout=dropout,
			bias=module.bias is not None,
			quantized=quantized,
			quantization_bits=quantization_bits,
			compute_dtype=compute_dtype,
		)
		
		# Copy original weights
		if not quantized:
			# For non-quantized, direct copy
			adapter_layer.linear.weight.data.copy_(module.weight.data)
			if module.bias is not None:
				adapter_layer.linear.bias.data.copy_(module.bias.data)
		else:
			# For quantized, need to set weights before quantization happens
			with torch.no_grad():
				adapter_layer.linear.weight.data = module.weight.data.clone()
				if module.bias is not None:
					adapter_layer.linear.bias.data = module.bias.data.clone()
		
		setattr(parent, child_name, adapter_layer)
		replaced_modules.add(f"{name_prefix}: {child_name}")
		
		# Track memory usage
		mem_info = adapter_layer.get_memory_footprint()
		encoder_key = 'text_encoder' if encoder_type == 'text' else 'vision_encoder'
		memory_stats[encoder_key]['base_mb'] += mem_info['base_memory_mb']
		memory_stats[encoder_key]['lora_mb'] += mem_info['lora_memory_mb']
		if method == "dora":
			memory_stats[encoder_key]['magnitude_mb'] += mem_info['magnitude_memory_mb']
		
		if verbose:
			statement = (
				f"Replaced {name_prefix}: {child_name} "
				f"[base: {mem_info['base_memory_mb']:.2f}MB @ {mem_info['bits']}bit, "
				f"{method_name}: {mem_info['lora_memory_mb']:.2f}MB"
			)
			if method == "dora":
				statement += f", Magnitude: {mem_info['magnitude_memory_mb']:.2f}MB]"
			else:
				statement += "]"
			print(statement)
	
	################################################ Encoders ###############################################
	
	# Text encoder
	if verbose: print("\n[TEXT ENCODER]")
	for name, module in model.transformer.named_modules():
		if isinstance(module, torch.nn.Linear) and any(t in name.split(".")[-1] for t in target_text_modules):
			parent_name, child_name = name.rsplit(".", 1) if "." in name else ("", name)
			parent = model.transformer if parent_name == "" else model.transformer.get_submodule(parent_name)
			replace_linear(parent, child_name, module, "Text", "text")
		elif isinstance(module, torch.nn.MultiheadAttention) and "in_proj" in target_text_modules:
			adapter_layer = AdapterClass(
				in_features=module.embed_dim,
				out_features=module.embed_dim * 3,
				rank=rank,
				alpha=alpha,
				dropout=dropout,
				bias=True,
				quantized=quantized,
				quantization_bits=quantization_bits,
				compute_dtype=compute_dtype,
			)
			with torch.no_grad():
				if not quantized:
					adapter_layer.linear.weight.data.copy_(module.in_proj_weight.data)
					adapter_layer.linear.bias.data.copy_(module.in_proj_bias.data)
				else:
					adapter_layer.linear.weight.data = module.in_proj_weight.data.clone()
					adapter_layer.linear.bias.data = module.in_proj_bias.data.clone()
			
			module.in_proj_weight = adapter_layer.linear.weight
			module.in_proj_bias = adapter_layer.linear.bias
			module.register_module(f"{method}_in_proj", adapter_layer)
			replaced_modules.add(f"Text: {name}.in_proj")
			
			mem_info = adapter_layer.get_memory_footprint()
			memory_stats['text_encoder']['base_mb'] += mem_info['base_memory_mb']
			memory_stats['text_encoder']['lora_mb'] += mem_info['lora_memory_mb']
			if method == "dora":
				memory_stats['text_encoder']['magnitude_mb'] += mem_info['magnitude_memory_mb']
			
			if verbose:
				statement = (
					f"Wrapped Text MultiheadAttention.{name}.in_proj "
					f"[base: {mem_info['base_memory_mb']:.2f}MB @ {mem_info['bits']}bit, "
					f"{method_name}: {mem_info['lora_memory_mb']:.2f}MB"
				)
				if method == "dora":
					statement += f", Magnitude: {mem_info['magnitude_memory_mb']:.2f}MB]"
				else:
					statement += "]"
				print(statement)
	
	# Vision encoder
	if verbose: print("\n[VISION ENCODER]")
	for name, module in model.visual.named_modules():
		if isinstance(module, torch.nn.Linear) and any(t in name.split(".")[-1] for t in target_vision_modules):
			parent_name, child_name = name.rsplit(".", 1) if "." in name else ("", name)
			parent = model.visual if parent_name == "" else model.visual.get_submodule(parent_name)
			replace_linear(parent, child_name, module, "Vision", "vision")
		elif isinstance(module, torch.nn.MultiheadAttention) and "in_proj" in target_vision_modules:
			adapter_layer = AdapterClass(
				in_features=module.embed_dim,
				out_features=module.embed_dim * 3,
				rank=rank,
				alpha=alpha,
				dropout=dropout,
				bias=True,
				quantized=quantized,
				quantization_bits=quantization_bits,
				compute_dtype=compute_dtype,
			)
			
			with torch.no_grad():
				if not quantized:
					adapter_layer.linear.weight.data.copy_(module.in_proj_weight.data)
					adapter_layer.linear.bias.data.copy_(module.in_proj_bias.data)
				else:
					adapter_layer.linear.weight.data = module.in_proj_weight.data.clone()
					adapter_layer.linear.bias.data = module.in_proj_bias.data.clone()
			
			module.in_proj_weight = adapter_layer.linear.weight
			module.in_proj_bias = adapter_layer.linear.bias
			module.register_module(f"{method}_in_proj", adapter_layer)
			replaced_modules.add(f"Vision: {name}.in_proj")
			
			mem_info = adapter_layer.get_memory_footprint()
			memory_stats['vision_encoder']['base_mb'] += mem_info['base_memory_mb']
			memory_stats['vision_encoder']['lora_mb'] += mem_info['lora_memory_mb']
			if method == "dora":
				memory_stats['vision_encoder']['magnitude_mb'] += mem_info['magnitude_memory_mb']
			
			if verbose:
				statement = (
					f"Wrapped Vision MultiheadAttention.{name}.in_proj "
					f"[base: {mem_info['base_memory_mb']:.2f}MB @ {mem_info['bits']}bit, "
					f"{method_name}: {mem_info['lora_memory_mb']:.2f}MB"
				)
				if method == "dora":
					statement += f", Magnitude: {mem_info['magnitude_memory_mb']:.2f}MB]"
				else:
					statement += "]"
				print(statement)
	############################################## Projections ##############################################
	
	# Text projection
	if verbose: print("\n[TEXT PROJ]")
	if hasattr(model, "text_projection") and isinstance(model.text_projection, torch.nn.Parameter):
		in_dim = model.text_projection.size(0)
		out_dim = model.text_projection.size(1)
		adapter_text_proj = AdapterClass(
			in_features=in_dim,
			out_features=out_dim,
			rank=rank,
			alpha=alpha,
			dropout=dropout,
			bias=False,
			quantized=quantized,
			quantization_bits=quantization_bits,
			compute_dtype=compute_dtype,
		)
		
		with torch.no_grad():
			if not quantized:
				adapter_text_proj.linear.weight.data.copy_(model.text_projection.t().data)
			else:
				adapter_text_proj.linear.weight.data = model.text_projection.t().data.clone()
		
		setattr(model, f"{method}_text_projection", adapter_text_proj)
		
		def encode_text(self, text):
			x = self.token_embedding(text).type(self.dtype)
			x = x + self.positional_embedding.type(self.dtype)
			x = x.permute(1, 0, 2)
			x = self.transformer(x)
			x = x.permute(1, 0, 2)
			x = self.ln_final(x)
			x = x[torch.arange(x.shape[0]), text.argmax(dim=-1)]
			return getattr(self, f"{method}_text_projection")(x)
		
		model.encode_text = encode_text.__get__(model, type(model))
		replaced_modules.add("Text: text_projection")
		
		mem_info = adapter_text_proj.get_memory_footprint()
		memory_stats['text_encoder']['base_mb'] += mem_info['base_memory_mb']
		memory_stats['text_encoder']['lora_mb'] += mem_info['lora_memory_mb']
		if method == "dora":
			memory_stats['text_encoder']['magnitude_mb'] += mem_info['magnitude_memory_mb']
		
		if verbose:
			statement = (
				f"Wrapped text_projection "
				f"[base: {mem_info['base_memory_mb']:.2f}MB @ {mem_info['bits']}bit, "
				f"{method_name}: {mem_info['lora_memory_mb']:.2f}MB"
			)
			if method == "dora":
				statement += f", Magnitude: {mem_info['magnitude_memory_mb']:.2f}MB]"
			else:
				statement += "]"
			print(statement)
	
	# Visual projection (ViT)
	if verbose: print("\n[VISION PROJ]")
	if hasattr(model.visual, "proj") and isinstance(model.visual.proj, torch.nn.Parameter):
		in_dim = model.visual.proj.size(0)
		out_dim = model.visual.proj.size(1)
		adapter_visual_proj = AdapterClass(
			in_features=in_dim,
			out_features=out_dim,
			rank=rank,
			alpha=alpha,
			dropout=dropout,
			bias=False,
			quantized=quantized,
			quantization_bits=quantization_bits,
			compute_dtype=compute_dtype,
		)
		
		with torch.no_grad():
			if not quantized:
				adapter_visual_proj.linear.weight.data.copy_(model.visual.proj.t().data)
			else:
				adapter_visual_proj.linear.weight.data = model.visual.proj.t().data.clone()
		
		setattr(model.visual, f"{method}_proj", adapter_visual_proj)
		
		def vit_forward(self, x: torch.Tensor):
			x = self.conv1(x)
			x = x.reshape(x.shape[0], x.shape[1], -1)
			x = x.permute(0, 2, 1)
			cls = self.class_embedding.to(x.dtype) + torch.zeros(
				x.shape[0], 1, x.shape[-1], dtype=x.dtype, device=x.device
			)
			x = torch.cat([cls, x], dim=1)
			x = x + self.positional_embedding.to(x.dtype)
			x = self.dropout(x)
			x = self.ln_pre(x)
			x = x.permute(1, 0, 2)
			x = self.transformer(x)
			x = x.permute(1, 0, 2)
			x = self.ln_post(x[:, 0, :])
			x = getattr(self, f"{method}_proj")(x)
			return x
		
		model.visual.forward = vit_forward.__get__(model.visual, type(model.visual))
		replaced_modules.add("Vision: transformer.proj")
		
		mem_info = adapter_visual_proj.get_memory_footprint()
		memory_stats['vision_encoder']['base_mb'] += mem_info['base_memory_mb']
		memory_stats['vision_encoder']['lora_mb'] += mem_info['lora_memory_mb']
		if method == "dora":
			memory_stats['vision_encoder']['magnitude_mb'] += mem_info['magnitude_memory_mb']
		
		if verbose:
			statement = (
				f"Wrapped visual.proj "
				f"[base: {mem_info['base_memory_mb']:.2f}MB @ {mem_info['bits']}bit, "
				f"{method_name}: {mem_info['lora_memory_mb']:.2f}MB"
			)
			if method == "dora":
				statement += f", Magnitude: {mem_info['magnitude_memory_mb']:.2f}MB]"
			else:
				statement += "]"
			print(statement)
	############################################################################################################

	if method == "lora" and verbose:
		print(f"\nApplied {method_name} to the following modules:")
		for module in sorted(replaced_modules):
			print(f" - {module}")

		print("\nMemory Footprint Summary:")
		print(f"{'Encoder':<20} {'Base (MB)':<15} {f'{method_name} (MB)':<15} {'Total (MB)':<15}")
		print("-"*70)
		
		for encoder, stats in memory_stats.items():
			total = stats['base_mb'] + stats['lora_mb']
			print(f"{encoder:<20} {stats['base_mb']:<15.2f} {stats['lora_mb']:<15.2f} {total:<15.2f}")
		
		overall_base = sum(s['base_mb'] for s in memory_stats.values())
		overall_lora = sum(s['lora_mb'] for s in memory_stats.values())
		overall_total = overall_base + overall_lora
		
		print("-"*70)
		print(f"{'TOTAL':<20} {overall_base:<15.2f} {overall_lora:<15.2f} {overall_total:<15.2f}")
		
		if quantized:
			# Calculate memory savings
			full_precision_base = overall_base * (32 / quantization_bits)
			savings = full_precision_base - overall_base
			savings_pct = (savings / full_precision_base) * 100
			
			print("\n" + "="*80)
			print("Quantization Savings:")
			print(f"  Full precision base: {full_precision_base:.2f} MB")
			print(f"  Quantized base: {overall_base:.2f} MB")
			print(f"  Memory saved: {savings:.2f} MB ({savings_pct:.1f}%)")
	
	if method == "dora" and verbose:
		print(f"\nApplied {method_name} to the following modules:")
		for module in sorted(replaced_modules):
			print(f" - {module}")

		print("\nMemory Footprint Summary:")
		print(f"{'Encoder':<20} {'Base (MB)':<15} {'LoRA (MB)':<15} {'Magnitude (MB)':<15} {'Total (MB)':<15}")
		print("-"*80)
		for encoder, stats in memory_stats.items():
			total = stats['base_mb'] + stats['lora_mb'] + stats['magnitude_mb']
			print(
				f"{encoder:<20} {stats['base_mb']:<15.2f} {stats['lora_mb']:<15.2f} "
				f"{stats['magnitude_mb']:<15.2f} {total:<15.2f}"
			)
		
		overall_base = sum(s['base_mb'] for s in memory_stats.values())
		overall_lora = sum(s['lora_mb'] for s in memory_stats.values())
		overall_magnitude = sum(s['magnitude_mb'] for s in memory_stats.values())
		overall_total = overall_base + overall_lora + overall_magnitude
		
		print("-"*80)
		print(
			f"{'TOTAL':<20} {overall_base:<15.2f} {overall_lora:<15.2f} "
			f"{overall_magnitude:<15.2f} {overall_total:<15.2f}"
		)
		
		if quantized:
			# Calculate memory savings
			full_precision_base = overall_base * (32 / quantization_bits)
			savings = full_precision_base - overall_base
			savings_pct = (savings / full_precision_base) * 100
			
			print("\n" + "="*80)
			print("Quantization Savings:")
			print(f"  Full precision base: {full_precision_base:.2f} MB")
			print(f"  Quantized base: {overall_base:.2f} MB")
			print(f"  Memory saved: {savings:.2f} MB ({savings_pct:.1f}%)")
		
		# DoRA-specific statistics
		print(f"\n{method_name} Statistics:")
		print(f"\tTrainable magnitude parameters: {overall_magnitude:.2f} MB")
		print(f"\tTrainable LoRA parameters: {overall_lora:.2f} MB")
		print(f"\tTotal trainable: {overall_lora + overall_magnitude:.2f} MB")
		print(f"\tFrozen directional base: {overall_base:.2f} MB")

	# Freeze all non-adapter parameters
	for name, param in model.named_parameters():
		param.requires_grad = "lora_A" in name or "lora_B" in name
		if method == "dora":
			param.requires_grad = param.requires_grad or "magnitude" in name
	
	return model

#############################################
# without quantization:
class LoRALinear(torch.nn.Module):
	def __init__(
			self,
			in_features: int,
			out_features: int,
			rank: int,
			alpha: float,
			dropout: float,
			bias: bool,
		):
		super(LoRALinear, self).__init__()
		# Original frozen pretrained linear layer from CLIP model
		self.linear = nn.Linear(in_features, out_features, bias=bias)
		self.weight = self.linear.weight
		self.bias = self.linear.bias if bias else None

		# Low-rank adaptation layers to update the original weights 
		self.lora_A = nn.Linear(in_features, rank, bias=False) # Maps input to a low-rank space
		self.lora_B = nn.Linear(rank, out_features, bias=False) # Maps low-rank space to output dimension

		self.dropout = nn.Dropout(p=dropout) # regularization to prevent overfitting
		self.scale = alpha / rank # magnitude of LoRA update

		nn.init.normal_(self.lora_A.weight, mean=0.0, std=1/rank) # Gaussian initialization 
		nn.init.zeros_(self.lora_B.weight)

		self.linear.weight.requires_grad = False # Freeze original weights
		if bias:
			self.linear.bias.requires_grad = False # Freeze original bias

	def forward(self, x: torch.Tensor) -> torch.Tensor:
		original_output = self.linear(x) # Original frozen pretrained CLIP output
		lora_output = self.lora_B(self.dropout(self.lora_A(x))) # LoRA update with dropout regularization
		lora_combined = original_output + self.scale * lora_output
		return lora_combined

def get_lora_clip(
		clip_model: torch.nn.Module,
		lora_rank: int,
		lora_alpha: float,
		lora_dropout: float,
		target_text_modules: List[str]=["in_proj", "out_proj", "c_fc", "c_proj"],
		target_vision_modules: List[str]=["in_proj", "out_proj", "q_proj", "k_proj", "v_proj", "c_fc", "c_proj"],
		verbose: bool=False,
	):
	model = copy.deepcopy(clip_model)
	replaced_modules = set()

	# Helper function to replace a linear layer
	def replace_linear(
		parent: torch.nn.Module, 
		child_name: str, 
		module: torch.nn.Linear, 
		name_prefix: str,
	):
		lora_layer = LoRALinear(
			in_features=module.in_features,
			out_features=module.out_features,
			rank=lora_rank,
			alpha=lora_alpha,
			dropout=lora_dropout,
			bias=module.bias is not None,
		)
		lora_layer.linear.weight.data.copy_(module.weight.data)
		if module.bias is not None:
			lora_layer.linear.bias.data.copy_(module.bias.data)
		setattr(parent, child_name, lora_layer)
		replaced_modules.add(f"{name_prefix}: {child_name}")
		if verbose: print(f"Replaced {name_prefix}: {child_name}")

	################################################ Encoders ###############################################
	################ process raw inputs into features, need adaptation for feature extraction ################

	# Text encoder
	for name, module in model.transformer.named_modules():
		# Pure Linear layers
		if isinstance(module, nn.Linear) and any(t in name.split(".")[-1] for t in target_text_modules):
			parent_name, child_name = name.rsplit(".", 1) if "." in name else ("", name)
			parent = model.transformer if parent_name == "" else model.transformer.get_submodule(parent_name)
			replace_linear(
				parent=parent, 
				child_name=child_name, 
				module=module, 
				name_prefix="Text"
			)
		# packed Q‑K‑V of MultiheadAttention
		elif isinstance(module, nn.MultiheadAttention) and "in_proj" in target_text_modules:
			lora_layer = LoRALinear(
				in_features=module.embed_dim,
				out_features=module.embed_dim * 3,
				rank=lora_rank,
				alpha=lora_alpha,
				dropout=lora_dropout,
				bias=True,
			)
			if lora_layer.linear.weight.shape != module.in_proj_weight.shape:
				print(f"Shape mismatch for Text QKV: expected {module.in_proj_weight.shape}, got {lora_layer.linear.weight.shape}")
				raise ValueError(f"LoRA rank {lora_rank} does not match module in_proj_weight shape {module.in_proj_weight.shape}")
			
			with torch.no_grad():
				lora_layer.linear.weight.data.copy_(module.in_proj_weight.data)
				lora_layer.linear.bias.data.copy_(module.in_proj_bias.data)

			# Replace the original in_proj_weight and in_proj_bias with LoRA layers
			module.in_proj_weight = lora_layer.linear.weight
			module.in_proj_bias = lora_layer.linear.bias
			module.register_module("lora_in_proj", lora_layer)
			replaced_modules.add(f"Text: {name}.in_proj")
			if verbose:
				print(
					f"Replaced Text: {name}.in_proj: {module.in_proj_weight.shape} --> "
					f"Wrapped Text MultiheadAttention.{name}.in_proj with LoRA"
				)

	# Vision encoder
	for name, module in model.visual.named_modules():
		# Linear layers
		if isinstance(module, nn.Linear) and any(t in name.split(".")[-1] for t in target_vision_modules):
			parent_name, child_name = name.rsplit(".", 1) if "." in name else ("", name)
			parent = model.visual if parent_name == "" else model.visual.get_submodule(parent_name)
			replace_linear(parent, child_name, module, "Vision")
		# Packed QKV of MultiheadAttention
		elif isinstance(module, nn.MultiheadAttention) and "in_proj" in target_vision_modules:
			lora_layer = LoRALinear(
				in_features=module.embed_dim,
				out_features=module.embed_dim * 3,
				rank=lora_rank,
				alpha=lora_alpha,
				dropout=lora_dropout,
				bias=True,
			)
			if lora_layer.linear.weight.shape != module.in_proj_weight.shape:
				print(f"Shape mismatch for Vision QKV: expected {module.in_proj_weight.shape}, got {lora_layer.linear.weight.shape}")
				raise ValueError(f"LoRA rank {lora_rank} does not match module in_proj_weight shape {module.in_proj_weight.shape}")

			with torch.no_grad():
				lora_layer.linear.weight.data.copy_(module.in_proj_weight.data)
				lora_layer.linear.bias.data.copy_(module.in_proj_bias.data)

			module.in_proj_weight = lora_layer.linear.weight
			module.in_proj_bias = lora_layer.linear.bias
			module.register_module("lora_in_proj", lora_layer)
			replaced_modules.add(f"Vision: {name}.in_proj")
			if verbose:
				print(
					f"Replaced Vision: {name}.in_proj: {module.in_proj_weight.shape} --> "
					f"Wrapped Vision MultiheadAttention.{name}.in_proj with LoRA"
				)
	################################################ Encoders ###############################################

	############################################## Projections ##############################################
	################## align features into a shared space (need adaptation for alignment) ##################
	# Text projection
	if hasattr(model, "text_projection") and isinstance(model.text_projection, nn.Parameter):
		in_dim = model.text_projection.size(0)
		out_dim = model.text_projection.size(1)
		lora_text_proj = LoRALinear(
			in_features=in_dim,
			out_features=out_dim,
			rank=lora_rank,
			alpha=lora_alpha,
			dropout=lora_dropout,
			bias=False,
		)
		if lora_text_proj.linear.weight.shape != (out_dim, in_dim):
			print(f"Shape mismatch for Text projection: expected {(out_dim, in_dim)}, got {lora_text_proj.linear.weight.shape}")
			raise ValueError(f"LoRA rank {lora_rank} does not match module text_projection shape {model.text_projection.shape}")
	
		with torch.no_grad():
			lora_text_proj.linear.weight.data.copy_(model.text_projection.t().data)
	
		model.lora_text_projection = lora_text_proj
	
		def encode_text(self, text):
			x = self.token_embedding(text).type(self.dtype)
			x = x + self.positional_embedding.type(self.dtype)
			x = x.permute(1, 0, 2)
			x = self.transformer(x)
			x = x.permute(1, 0, 2)
			x = self.ln_final(x)
			x = x[torch.arange(x.shape[0]), text.argmax(dim=-1)]
			return self.lora_text_projection(x)

		model.encode_text = encode_text.__get__(model, type(model))
		replaced_modules.add("Text: text_projection")
		if verbose:
			print(f"Wrapped text_projection with LoRA")

	# Visual projection (ViT)
	if hasattr(model.visual, "proj") and isinstance(model.visual.proj, nn.Parameter):
		in_dim = model.visual.proj.size(0)
		out_dim = model.visual.proj.size(1)
		lora_visual_proj = LoRALinear(
			in_features=in_dim,
			out_features=out_dim,
			rank=lora_rank,
			alpha=lora_alpha,
			dropout=lora_dropout,
			bias=False,
		)
		if lora_visual_proj.linear.weight.shape != (out_dim, in_dim):
			print(f"Shape mismatch for Vision projection: expected {(out_dim, in_dim)}, got {lora_visual_proj.linear.weight.shape}")
			raise ValueError(f"LoRA rank {lora_rank} does not match module visual.proj shape {model.visual.proj.shape}")
		with torch.no_grad():
			lora_visual_proj.linear.weight.data.copy_(model.visual.proj.t().data)

		model.visual.lora_proj = lora_visual_proj
	
		def vit_forward(self, x: torch.Tensor):
			x = self.conv1(x)
			x = x.reshape(x.shape[0], x.shape[1], -1)
			x = x.permute(0, 2, 1) # B, N, C
			cls = self.class_embedding.to(x.dtype) + torch.zeros(x.shape[0], 1, x.shape[-1], dtype=x.dtype, device=x.device)
			x = torch.cat([cls, x], dim=1)
			x = x + self.positional_embedding.to(x.dtype)
			x = self.dropout(x)
			x = self.ln_pre(x)
			x = x.permute(1, 0, 2) # N, B, C
			x = self.transformer(x)
			x = x.permute(1, 0, 2) # B, N, C
			x = self.ln_post(x[:, 0, :]) # CLS token
			x = self.lora_proj(x) # LoRA projection Head
			return x

		model.visual.forward = vit_forward.__get__(model.visual, type(model.visual))
		replaced_modules.add("Vision: transformer.proj")

		if verbose:
			print(f"Wrapped visual.proj with LoRA")
	############################################## Projections ##############################################

	if verbose:
		print("\n><>< Applied LoRA to the following modules:")
		for module in sorted(replaced_modules):
			print(f" - {module}")

	# Freeze all non-LoRA parameters:
	# base model’s weights (and their associated dropout layers) are frozen
	for name, param in model.named_parameters():
		param.requires_grad = "lora_A" in name or "lora_B" in name

	return model
#############################################

# download, process and store image
def _process_image_for_storage(
		img_path: str,
		target_size: tuple,
		large_image_threshold_mb: float,
		verbose: bool=False
	) -> bool:
	if not os.path.exists(img_path):
		if verbose:
			print(f"Image file not found for processing: {img_path}")
		return False

	file_size_bytes = os.path.getsize(img_path)
	large_image_threshold_bytes = large_image_threshold_mb * 1024 * 1024

	# If image is already small, just convert to JPEG and return
	if file_size_bytes <= large_image_threshold_bytes:
		if verbose:
			print(f"\timage size: {file_size_bytes / 1024 / 1024:.2f} <= (threshold: {large_image_threshold_mb} MB) => stored unchanged.")
		return True

	if not isinstance(target_size, (tuple, list)) or len(target_size) != 2:
		if verbose:
			print(f"Invalid target_size: {target_size}. Must be a tuple/list of 2 integers.")
		raise ValueError(f"Invalid target_size: {target_size}. Must be a tuple/list of 2 integers.")

	try:
		target_size = (int(target_size[0]), int(target_size[1]))
	except (ValueError, TypeError) as e:
		if verbose:
			print(f"Invalid target_size: {target_size}. Must be a tuple/list of 2 integers. Error: {e}")
		raise ValueError(f"Invalid target_size: {target_size}. Must be a tuple/list of 2 integers.") from e

	try:
		with Image.open(img_path) as img:
			img = img.convert("RGB")
			original_size = img.size
			if file_size_bytes > large_image_threshold_bytes:
				# Only thumbnail if current dimensions are larger than target size
				if img.size[0] > target_size[0] or img.size[1] > target_size[1]:
					if verbose:
						print(
							f"\tCreating thumbnail"
							f"(Original dimensions: {original_size[0]}x{original_size[1]}, "
							f"File size: {file_size_bytes / 1024 / 1024:.2f} MB) "
							f"=> Target size: {target_size})"
						)
					img.thumbnail(target_size, resample=Image.Resampling.LANCZOS)
					action_taken = "Thumbnailed"
				else:
					if verbose:
						print(f"Large image {os.path.basename(img_path)} within target_size {target_size}. Converting to JPEG.")
					action_taken = "only JPEG-ified"
			img.save(
				fp=img_path, # Overwrite the original file
				format="JPEG",
				quality=100,
				optimize=True,
				progressive=True,
			)
			new_file_size_bytes = os.path.getsize(img_path)
			if verbose:
				print(
					f"\t{action_taken}"
					f"(New size: {img.size[0]}x{img.size[1]}, "
					f"New file size: {new_file_size_bytes / 1024 / 1024:.2f} MB)."
				)
		with Image.open(img_path) as img:
			img.verify()
		return True
	except (IOError, SyntaxError, Image.DecompressionBombError) as e:
		if verbose:
			print(f"Error processing image {img_path} for thumbnail/optimization: {e}")
		if os.path.exists(img_path):
			os.remove(img_path)
		return False
	except Exception as e:
		if verbose:
			print(f"An unexpected error occurred during image processing for {img_path}: {e}")
		if os.path.exists(img_path):
			try:
				os.remove(img_path)
			except OSError as remove_error:
				print(f"Failed to remove corrupted image {img_path}: {remove_error}")
			os.remove(img_path)
		return False

def download_image(
		row,
		session, 
		image_dir, 
		total_rows,
		retries=1, 
		backoff_factor=0.5,
		download_timeout=15,
		enable_thumbnailing: bool = False,
		thumbnail_size: tuple = (500, 500),
		large_image_threshold_mb: float = 2.0,
		verbose: bool = False,
	):
	t0 = time.time()
	rIdx = row.name
	image_url = row['img_url']
	image_id = row['id']
	image_path = os.path.join(image_dir, f"{image_id}.jpg")

	headers = {
		'Content-type': 'application/json',
		'Accept': 'application/json; text/plain; */*',
		'Cache-Control': 'no-cache',
		'Connection': 'keep-alive',
		'Pragma': 'no-cache',
	}

	# --- Step 1: Check if image already exists ---
	if os.path.exists(image_path):
		try:
			with Image.open(image_path) as img:
				img.verify()
			if enable_thumbnailing:
				if not _process_image_for_storage(
					img_path=image_path, 
					target_size=thumbnail_size, 
					large_image_threshold_mb=large_image_threshold_mb, 
					verbose=verbose
				):
					if verbose: print(f"Existing image {image_path} valid but re-processing failed. Re-downloading...")
				else:
					if verbose: print(f"{rIdx:<10}/ {total_rows:<10}{image_id:<150} (Skipping existing & processed) {time.time()-t0:.1f} s")
					return True
			else:
				if verbose: print(f"{rIdx:<10}/ {total_rows:<10}{image_id:<150} (Skipping existing raw) {time.time()-t0:.1f} s")
				return True
		except (IOError, SyntaxError, Image.DecompressionBombError) as e:
			print(f"Existing image {image_path} is invalid: {e}, re-downloading...")
			os.remove(image_path)
		except Exception as e:
			print(f"Unexpected error checking {image_path}: {e}")
			os.remove(image_path)

	# --- Step 2: Attempt download ---
	attempt = 0
	while attempt < retries:
		try:
			# Try with SSL verification
			response = session.get(
				url=image_url, 
				headers=headers,
				timeout=download_timeout,
			)
			response.raise_for_status()
		except requests.exceptions.SSLError as ssl_err:
			print(f"[{rIdx}/{total_rows}] SSL error. Retrying without verification: {ssl_err}")
			try:
				response = session.get(
					url=image_url,
					headers=headers,
					timeout=download_timeout, 
					verify=False,
				)
				response.raise_for_status()
			except Exception as fallback_err:
				print(f"[{rIdx}/{total_rows}] Retry without verification failed: {fallback_err}")
				attempt += 1
				time.sleep(backoff_factor * (2 ** attempt))
				continue  # Retry loop
		except (RequestException, IOError) as e:
			attempt += 1
			print(f"<!> [{rIdx}/{total_rows}] {e}, retrying ({attempt}/{retries})")
			time.sleep(backoff_factor * (2 ** attempt))
			continue

		try:
			with open(image_path, 'wb') as f:
				f.write(response.content)
			with Image.open(image_path) as img:
				img.verify()
			if not _process_image_for_storage(
				img_path=image_path, 
				target_size=thumbnail_size, 
				large_image_threshold_mb=large_image_threshold_mb, 
				verbose=verbose
			):
				raise ValueError(f"Failed to process image {image_id} after download.")
			if verbose: print(f"{rIdx:<10}/ {total_rows:<10}{image_id:<150}{time.time()-t0:.1f} s")
			return True
		except (SyntaxError, Image.DecompressionBombError, ValueError) as e:
			print(f"[{rIdx}/{total_rows}] Downloaded image {image_id} is invalid: {e}")
			break
		except Exception as e:
			print(f"[{rIdx}/{total_rows}] Unexpected error after download: {e}")
			attempt += 1
			time.sleep(backoff_factor * (2 ** attempt))

	# --- Step 3: Clean up if failed ---
	if os.path.exists(image_path):
		if verbose: print(f"removing broken img: {image_path}")
		os.remove(image_path)
	
	if verbose: print(f"[{rIdx}/{total_rows}] Failed downloading {image_id} after {retries} attempts.")

	return False

def get_synchronized_df_img(
		df: pd.DataFrame, 
		synched_fpath: str,
		nw: int,
		thumbnail_size: tuple=(1000, 1000),
		large_image_threshold_mb: float=2.0,
		enable_thumbnailing: bool=False,
		TIMEOUT: int=30,
	):
	# synched_fpath = os.path.join(os.path.dirname(image_dir), "metadata_multi_label_synched.csv")
	image_dir = os.path.join(os.path.dirname(synched_fpath), "images")
	if os.path.exists(synched_fpath):
		print(f"Found existing synchronized dataset at {synched_fpath}. Loading...")
		return pd.read_csv(
			filepath_or_buffer=synched_fpath,
			on_bad_lines='skip',
			dtype=dtypes,
			low_memory=False,
		)

	print(f"Synchronizing {df.shape[0]} images using {nw} CPUs...")
	if enable_thumbnailing:
		print(f"Image processing enabled: images > {large_image_threshold_mb} MB will be thumbnailed to {thumbnail_size}.")
	else:
		print("Image processing disabled: raw images will be downloaded as is.")
	print(f"Saving synchronized images to {image_dir}...")
	successful_rows = [] # List to keep track of successful downloads
	with requests.Session() as session:
		with ThreadPoolExecutor(max_workers=nw) as executor:
			futures = {
				executor.submit(
					download_image, 
					row=row, 
					session=session, 
					image_dir=image_dir, 
					total_rows=df.shape[0],
					retries=2, 
					backoff_factor=0.5,
					download_timeout=TIMEOUT,
					enable_thumbnailing=enable_thumbnailing,
					thumbnail_size=thumbnail_size,
					large_image_threshold_mb=large_image_threshold_mb,
				): idx for idx, row in df.iterrows()
			}
			for future in as_completed(futures):
				original_df_idx = futures[future]
				try:
					success = future.result() # (True/False) from download_image
					if success:
						successful_rows.append(original_df_idx) # Keep track of successfully downloaded rows
				except Exception as e:
					print(f"Unexpected error: {e} for {original_df_idx}")

	print(f"<<>> Total successful image downloads: {len(successful_rows)}/{df.shape[0]}")

	print(f"cleaning {type(df)} {df.shape} with {len(successful_rows)} succeeded downloaded images [functional URL]...")

	syched_df = df.loc[successful_rows].copy() # keep only the successfully downloaded rows
	print(f"syched_df: {type(syched_df)} {syched_df.shape} {list(syched_df.columns)}")

	actual_files_in_dir = [f for f in os.listdir(image_dir) if os.path.isfile(os.path.join(image_dir, f))]
	img_dir_size = sum(os.path.getsize(os.path.join(image_dir, f)) for f in actual_files_in_dir) * 1e-9  # GB

	print(f"Dir: {image_dir} contains {len(actual_files_in_dir)} file(s) | total size: {img_dir_size:.1f} GB")

	print(f"Saving synchronized dataset to {synched_fpath}...")
	syched_df.to_csv(synched_fpath, index=False)
	try:
		syched_df.to_excel(synched_fpath.replace('.csv', '.xlsx'), index=False)
	except Exception as e:
		print(f"Failed to write Excel file: {e}")

	return syched_df


def _google_llm_response(model_id: str, input_prompt: str, llm_response: str, max_kws: int, verbose: bool = False) -> Optional[List[str]]:
		print(f"Handling Google response [model_id: {model_id}]...")
		print(f"Raw response (repr): {repr(llm_response)}")
		
		# Find all potential list-like structures
		list_matches = re.findall(r"\[.*?\]", llm_response, re.DOTALL)
		print(f"All bracketed matches: {list_matches}")
		
		# Look for a list with three quoted strings
		list_match = re.search(
				r"\[\s*['\"][^'\"]*['\"](?:\s*,\s*['\"][^'\"]*['\"]){2}\s*\]",
				llm_response, re.DOTALL
		)
		
		if list_match:
				final_list_str = list_match.group(0)
				print(f"Found potential list: '{final_list_str}'")
		else:
				print("Error: Could not find a valid list in the response.")
				# attempt to extract comma-separated keywords
				match = re.search(r"([\w\s\-]+(?:,\s*[\w\s\-]+){2,})", llm_response, re.DOTALL)
				if match:
						keywords = [kw.strip() for kw in match.group(1).split(',')]
						keywords = [re.sub(r'[\d#]', '', kw).strip() for kw in keywords if kw.strip()]
						processed_keywords = []
						for kw in keywords[:3]:
								cleaned_keyword = re.sub(r'\s+', ' ', kw)
								if cleaned_keyword and cleaned_keyword not in processed_keywords:
										processed_keywords.append(cleaned_keyword)
						if len(processed_keywords) >= 3:
								print(f"Fallback extracted {len(processed_keywords)} keywords: {processed_keywords}")
								return processed_keywords[:3]
				print("Error: No valid list or keywords found.")
				return None
		
		# Clean the string (handle smart quotes and normalize)
		cleaned_string = final_list_str.replace("“", '"').replace("”", '"').replace("’", "'").replace("‘", "'")
		print(f"Cleaned string: '{cleaned_string}'")
		
		# Parse the string into a Python list
		try:
				keywords_list = ast.literal_eval(cleaned_string)
				# Validate: must be a list of strings
				if not (isinstance(keywords_list, list) and all(isinstance(item, str) for item in keywords_list)):
						print("Error: Extracted string is not a valid list of strings.")
						return None
				
				# Post-process: remove numbers, special characters, and duplicates
				processed_keywords = []
				for keyword in keywords_list:
						# Remove numbers and special characters
						cleaned_keyword = re.sub(r'[\d#]', '', keyword).strip()
						cleaned_keyword = re.sub(r'\s+', ' ', cleaned_keyword)
						# Optionally exclude abbreviations (e.g., single letters or common historical abbreviations)
						if len(cleaned_keyword) > 2 or cleaned_keyword.lower() not in {'u.s.', 'wwii', 'raf', 'nato', 'mt.'}:
								if cleaned_keyword and cleaned_keyword not in processed_keywords:
										processed_keywords.append(cleaned_keyword)
				
				if len(processed_keywords) > max_kws:
					processed_keywords = processed_keywords[:max_kws]
				
				print(f"Successfully extracted {len(processed_keywords)} keywords: {processed_keywords}")
				return processed_keywords
		
		except Exception as e:
				print(f"Error parsing the list: {e}")
				print(f"Problematic string: '{cleaned_string}'")
				return None

def _microsoft_llm_response(model_id: str, input_prompt: str, llm_response: str, max_kws: int, verbose: bool = False):
		print(f"Handling Microsoft response model_id: {model_id}...")
		
		# The model output is at the end after the [/INST] tag
		# Split by lines and look for the content after the last [/INST]
		lines = llm_response.strip().split('\n')
		
		# Find the content after the last [/INST] tag
		model_output = None
		for i, line in enumerate(lines):
				if '[/INST]' in line:
						# Get everything after this line
						model_output = '\n'.join(lines[i+1:]).strip()
						break
		
		if not model_output:
				print("Error: Could not find model output after [/INST] tag.")
				return None
		
		print(f"Model output: {model_output}")
		
		# Look for the list in the model output
		match = re.search(r"(\[.*?\])", model_output, re.DOTALL)
		
		if not match:
				print("Error: Could not find a list in the Microsoft response.")
				return None
				
		final_list_str = match.group(1)
		print(f"Found list string: {final_list_str}")
		
		# Clean the string - replace single quotes with double quotes for JSON
		cleaned_string = final_list_str.replace("'", '"')
		
		# Replace smart quotes with standard straight quotes
		cleaned_string = cleaned_string.replace("“", '"').replace("”", '"').replace("’", "'").replace("‘", "'")
		
		# Remove any apostrophes inside words (like "don't" -> "dont")
		cleaned_string = re.sub(r'(\w)\'(\w)', r'\1\2', cleaned_string)

		if cleaned_string == "[]":
				print("Model returned an empty list.")
				return []

		try:
				# Use json.loads to parse the JSON-like string
				keywords_list = json.loads(cleaned_string)
				
				# Ensure the parsed result is a list of strings
				if not (isinstance(keywords_list, list) and all(isinstance(item, str) for item in keywords_list)):
						print("Error: Extracted string is not a valid list of strings.")
						return None
				
				# Post-process to enforce rules
				processed_keywords = []
				for keyword in keywords_list:
						# Remove numbers and special characters
						cleaned_keyword = re.sub(r'[\d#]', '', keyword).strip()
						cleaned_keyword = re.sub(r'\s+', ' ', cleaned_keyword)
						
						if cleaned_keyword and cleaned_keyword not in processed_keywords:
								processed_keywords.append(cleaned_keyword)
								
				if len(processed_keywords) > max_kws:
						processed_keywords = processed_keywords[:max_kws]
						
				if not processed_keywords:
						print("Error: No valid keywords found after processing.")
						return None
						
				print(f"Successfully extracted {len(processed_keywords)} keywords: {processed_keywords}")
				return processed_keywords
				
		except json.JSONDecodeError as e:
				print(f"Error parsing the list with JSON: {e}")
				print(f"Problematic string: {cleaned_string}")
				
				# try ast.literal_eval if JSON fails
				try:
						import ast
						keywords_list = ast.literal_eval(final_list_str)
						if isinstance(keywords_list, list) and all(isinstance(item, str) for item in keywords_list):
								print(f"Using ast fallback: {keywords_list}")
								return keywords_list
				except:
						pass
						
				return None
				
		except Exception as e:
				print(f"An unexpected error occurred: {e}")
				return None

def _mistral_llm_response(
		model_id: str,
		input_prompt: str,
		llm_response: str,
		max_kws: int,
		verbose: bool = False
) -> Optional[List[str]]:
		"""
		Extract and clean keywords from Mistral LLM response.

		Returns:
				List[str]: Cleaned keywords, or None if extraction fails
		"""

		# ------------------------------------------------------------------
		# Helper: remove redundant subphrases like "Division" if
		# "motorized Troops Division" is also present.
		# Only removes single-token keywords that appear as a whole token
		# inside another, longer keyword.
		# ------------------------------------------------------------------
		def dedupe_redundant_subphrases(keywords: List[str], verbose: bool = False) -> List[str]:
				if not keywords:
						return keywords

				lowered = [k.lower() for k in keywords]
				keep: List[str] = []

				if verbose:
						print("\n[DEBUG] Running dedupe_redundant_subphrases()")
						print(f"[DEBUG]   Input keywords: {keywords}")

				for i, (kw, kw_l) in enumerate(zip(keywords, lowered)):
						tokens = kw_l.split()
						redundant = False

						# Only consider single-token keywords for now
						if len(tokens) == 1:
								for j, other_l in enumerate(lowered):
										if j == i:
												continue
										other_tokens = other_l.split()
										# If this single token appears as a whole token
										# inside another, longer keyword, treat as redundant.
										if kw_l in other_tokens and len(other_tokens) > 1:
												redundant = True
												if verbose:
														print(f"[DEBUG]   '{kw}' → REJECTED as redundant (sub-token of '{keywords[j]}')")
												break

						if not redundant:
								keep.append(kw)

				if verbose:
						print(f"[DEBUG]   Output keywords after redundancy dedupe: {keep}\n")

				return keep

		# ------------------------------------------------------------------
		# Step 1: Find the list line
		# ------------------------------------------------------------------
		lines = llm_response.strip().split('\n')

		if verbose:
				print(f"[DEBUG] Split response into {len(lines)} lines")

		list_line = None
		for i, line in enumerate(lines):
				line_stripped = line.strip()
				if line_stripped.startswith('[') and line_stripped.endswith(']'):
						list_line = line_stripped
						if verbose:
								print(f"[DEBUG] Found list at line {i}: {list_line}")
						break

		if not list_line:
				if verbose:
						print("[ERROR] Could not find a list pattern [...] in response")
						print("[DEBUG] Last few lines inspected:")
						for j, line in enumerate(lines[-5:]):  # show last 5 lines
								print(f"  {j}: {repr(line[:100])}")
				return None

		# ------------------------------------------------------------------
		# Step 2: Normalize quotes
		# ------------------------------------------------------------------
		quote_map = str.maketrans(
				{
						'“': '"',
						'”': '"',
						'‘': "'",
						'’': "'",
				}
		)
		cleaned_string = list_line.translate(quote_map)

		if verbose:
				print(f"[DEBUG] After quote normalization: {cleaned_string}")

		# ------------------------------------------------------------------
		# Step 3: Handle empty list
		# ------------------------------------------------------------------
		if cleaned_string == "[]":
				if verbose:
						print("[INFO] Model returned empty list []")
				return []

		# ------------------------------------------------------------------
		# Step 4: Parse with ast.literal_eval
		# ------------------------------------------------------------------
		try:
				keywords_list = ast.literal_eval(cleaned_string)
				if verbose:
						print(f"[DEBUG] ✓ ast.literal_eval succeeded")
						print(f"[DEBUG]   Type: {type(keywords_list)}")
						print(f"[DEBUG]   Raw content: {keywords_list}")
		except Exception as e:
				if verbose:
						print(f"[ERROR] ast.literal_eval failed: {type(e).__name__}: {e}")
						print(f"[DEBUG] Failed string: {cleaned_string}")
				return None

		# ------------------------------------------------------------------
		# Step 5: Validate it's a list of strings
		# ------------------------------------------------------------------
		if not isinstance(keywords_list, list):
				if verbose:
						print(f"[ERROR] Parsed result is not a list (got {type(keywords_list)})")
				return None

		if not all(isinstance(item, str) for item in keywords_list):
				if verbose:
						print(f"[ERROR] List contains non-string items")
						print(f"[DEBUG] Item types: {[type(x) for x in keywords_list]}")
				return None

		if verbose:
				print(f"[DEBUG] Validated as list of {len(keywords_list)} strings")

		# ------------------------------------------------------------------
		# Step 6: Process keywords (numeric filter, cleaning, dedupe)
		# ------------------------------------------------------------------
		processed_keywords: List[str] = []

		for i, keyword in enumerate(keywords_list):
				original = keyword

				# Reject keywords that are ONLY digits/special chars
				# But preserve keywords like "MG 42", "StuG III", "3rd Infantry"
				if re.fullmatch(r'[\d\s\-#]+', keyword.strip()):
						if verbose:
								print(f"[DEBUG] Item {i}: '{original}' → REJECTED (purely numeric/special)")
						continue

				# Clean: collapse whitespace, strip leading/trailing whitespace
				# Do NOT strip digits that are part of the keyword
				cleaned_keyword = re.sub(r'\s+', ' ', keyword).strip()

				# Minimum length check
				if len(cleaned_keyword) < 2:
						if verbose:
								print(f"[DEBUG] Item {i}: '{original}' → '{cleaned_keyword}' → REJECTED (too short)")
						continue

				# Check for duplicates (case-insensitive)
				if cleaned_keyword.lower() in [k.lower() for k in processed_keywords]:
						if verbose:
								print(f"[DEBUG] Item {i}: '{original}' → '{cleaned_keyword}' → REJECTED (duplicate)")
						continue

				processed_keywords.append(cleaned_keyword)

				if verbose:
						if original != cleaned_keyword:
								print(f"[DEBUG] Item {i}: '{original}' → '{cleaned_keyword}' → KEPT (cleaned)")
						else:
								print(f"[DEBUG] Item {i}: '{original}' → KEPT (unchanged)")

				# Early stop if we've reached max_kws
				if len(processed_keywords) >= max_kws:
						if verbose:
								print(f"[DEBUG] Reached max_kws={max_kws}, stopping further processing")
						break

		# ------------------------------------------------------------------
		# Step 7: Redundancy reduction (subphrase dedupe)
		# ------------------------------------------------------------------
		if not processed_keywords:
				if verbose:
						print("[ERROR] No valid keywords remaining after initial processing")
				return None

		if verbose:
				print(f"\n[DEBUG] Keywords before redundancy dedupe: {processed_keywords}")

		deduped_keywords = dedupe_redundant_subphrases(processed_keywords, verbose=verbose)

		# Safety: enforce max_kws again after dedupe (though it shouldn't increase)
		final_keywords = deduped_keywords[:max_kws]

		if not final_keywords:
				if verbose:
						print("[ERROR] No valid keywords remaining after redundancy dedupe")
				return None

		if verbose:
				print(f"\n[SUCCESS] Extracted {len(final_keywords)} keyword(s): {final_keywords}\n")

		return final_keywords

def _nousresearch_llm_response(model_id: str, input_prompt: str, llm_response: str, max_kws: int, verbose: bool = False):
		print(f"Handling NousResearch response model_id: {model_id}...")
		print(f"Raw response (repr): {repr(llm_response)}")  # Debug hidden characters
		
		# Strip code block markers (```python
		cleaned_response = re.sub(r'```python\n|```', '', llm_response)
		print(f"Cleaned response (repr): {repr(cleaned_response)}")  # Debug
		
		# Look for a list with three quoted strings after [/INST]
		list_match = re.search(
				r"\[/INST\][\s\S]*?(\[\s*['\"][^'\"]*['\"](?:\s*,\s*['\"][^'\"]*['\"]){2}\s*\])",
				cleaned_response, re.DOTALL
		)
		
		if list_match:
				potential_list = list_match.group(1)
				print(f"Found potential list: '{potential_list}'")
		else:
				print("Error: Could not find any complete list patterns after [/INST].")
				# try any three-item list
				list_match = re.search(
						r"\[\s*['\"][^'\"]*['\"](?:\s*,\s*['\"][^'\"]*['\"]){2}\s*\]",
						cleaned_response, re.DOTALL
				)
				if list_match:
						potential_list = list_match.group(0)
						print(f"Fallback list: '{potential_list}'")
				else:
						print("Error: No list found in response.")
						# Debug all bracketed matches
						matches = re.findall(r"\[.*?\]", cleaned_response, re.DOTALL)
						print(f"All bracketed matches: {matches}")
						return None
		
		# Clean the string - replace smart quotes and normalize
		cleaned_string = potential_list.replace("“", '"').replace("”", '"').replace("’", "'").replace("‘", "'")
		print(f"Cleaned string: '{cleaned_string}'")
		
		# Use ast.literal_eval to parse the string into a Python list
		try:
				keywords_list = ast.literal_eval(cleaned_string)
				# Validate: must be a list of strings
				if not (isinstance(keywords_list, list) and all(isinstance(item, str) for item in keywords_list)):
						print("Error: Extracted string is not a valid list of strings.")
						return None
				
				# Post-process: remove numbers, special characters, and duplicates
				processed_keywords = []
				for keyword in keywords_list:
						cleaned_keyword = re.sub(r'[\d#]', '', keyword).strip()
						cleaned_keyword = re.sub(r'\s+', ' ', cleaned_keyword)
						if cleaned_keyword and cleaned_keyword not in processed_keywords:
								processed_keywords.append(cleaned_keyword)
				
				if len(processed_keywords) > max_kws:
					processed_keywords = processed_keywords[:max_kws]
				if not processed_keywords:
					if verbose:
						print("Error: No valid keywords found after processing.")
					return None
				if verbose:
					print(f"Successfully extracted {len(processed_keywords)} keywords: {processed_keywords}")
				return processed_keywords
		
		except Exception as e:
				print(f"Error parsing the list: {e}")
				print(f"Problematic string: '{cleaned_string}'")
				# Fallback: extract quoted strings
				try:
						manual_matches = re.findall(r"['\"]([^'\"]+)['\"]", cleaned_string)
						if manual_matches:
								print(f"Using fallback extraction: {manual_matches}")
								return manual_matches[:3]
						return None
				except Exception as e:
						print(f"Fallback extraction failed: {e}")
						return None

def _llama_llm_response(model_id: str, input_prompt: str, llm_response: str, max_kws: int, verbose: bool = True):
		def _normalize_text(s: str) -> str:
				"""Normalize text for comparison (case folding, unicode normalization)."""
				s = unicodedata.normalize("NFKD", s or "")
				s = "".join(ch for ch in s if not unicodedata.combining(ch))
				return s.lower()

		def _token_clean(s: str) -> str:
				"""Clean and normalize whitespace."""
				return re.sub(r"\s+", " ", (s or "").strip())

		def _has_letter(s: str) -> bool:
				"""Check if string contains letters."""
				return bool(re.search(r"[A-Za-z]", s or ""))

		def _is_punct_only(s: str) -> bool:
				"""Check if string contains only punctuation."""
				return bool(s) and bool(re.fullmatch(r"[\W_]+", s))

		def _looks_like_abbrev(s: str) -> bool:
				"""Heuristic to detect real abbreviations, not normal capitalized words."""
				# Skip if it's a normal multi-word phrase
				if ' ' in s:
						return False
						
				# Real abbreviation patterns
				if re.search(r"[.&/]", s):
						return True
						
				# Very short ALL-CAPS (2-3 chars) like "USA", "UK", "SP"
				if len(s) <= 3 and s.isalpha() and s.isupper():
						return True
						
				# Mixed case words are not abbreviations
				if not s.isupper():
						return False
						
				# For longer ALL-CAPS words, only flag if they look like acronyms
				# (all caps with no vowels or very short)
				if len(s) >= 4 and s.isupper():
						# Check if it has vowels - if no vowels, likely acronym
						if not re.search(r'[AEIOUaeiou]', s):
								return True
						# Otherwise, it's probably just a capitalized normal word
						return False
						
				return False

		# Temporal words to exclude
		TEMPORAL_WORDS = {
				"morning", "evening", "night", "noon", "midnight", "today", "yesterday", "tomorrow",
				"spring", "summer", "autumn", "fall", "winter", "weekend", "weekday",
				"monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday",
				"january", "february", "march", "april", "may", "june", "july", "august", 
				"september", "october", "november", "december", "century", "centuries", 
				"year", "years", "month", "months", "day", "days", "decade", "decades", "time", "times"
		}

		def _is_temporal_word(s: str) -> bool:
				"""Check if word is temporal."""
				return _normalize_text(s) in TEMPORAL_WORDS

		def _is_valid_form(s: str) -> bool:
				"""Validate keyword form."""
				if not s:
						return False
				if len(s) < 2:
						return False
				if _is_punct_only(s):
						return False
				if re.search(r"\d", s):
						return False
				if not _has_letter(s):
						return False
				if _is_temporal_word(s):
						return False
						
				tokens = [t for t in re.split(r"\s+", s) if t]
				if tokens and all(_normalize_text(t) in STOPWORDS for t in tokens):
						return False
						
				if _looks_like_abbrev(s):
						return False
						
				return True

		def _appears_in_description(candidate: str, description_text: str) -> bool:
				"""Check if keyword appears in original description with flexible matching."""
				if not description_text:
						return True
						
				cand_norm = _normalize_text(candidate)
				desc_norm = _normalize_text(description_text)
				
				# Direct substring match
				if cand_norm in desc_norm:
						return True
						
				# Word-level matching for multi-word keywords
				cand_words = cand_norm.split()
				desc_words = desc_norm.split()
				
				# Check if all words in candidate appear in description
				if all(any(cand_word in desc_word for desc_word in desc_words) for cand_word in cand_words):
						return True
						
				# Check for partial matches
				for desc_word in desc_words:
						if any(cand_word in desc_word for cand_word in cand_words):
								return True
								
				return False

		# ---------- Response Extraction Utilities ----------
		def _after_last_inst(text: str) -> str:
				"""Extract content after last [/INST] tag."""
				matches = list(re.finditer(r"\[/INST\]", text or ""))
				if not matches:
						return (text or "").strip()
				return text[matches[-1].end():].strip()

		def _before_last_inst(text: str) -> str:
				"""Extract content before last [/INST] tag."""
				matches = list(re.finditer(r"\[/INST\]", text or ""))
				if not matches:
						return (text or "").strip()
				return text[:matches[-1].start()].strip()

		def _strip_codeblocks(s: str) -> str:
				"""Remove code blocks from text."""
				s = re.sub(r"```.*?```", "", s or "", flags=re.DOTALL)
				s = re.sub(r"`[^`]*`", "", s)
				return s

		# ---------- Parsing Strategies ----------
		def _parse_python_lists(s: str):
				"""Find and parse Python list literals."""
				pattern = r"\[\s*(?:(['\"])(?:(?:(?!\1).)*)\1\s*(?:,\s*(['\"])(?:(?:(?!\2).)*)\2\s*)*)?\]"
				for m in re.finditer(pattern, s or "", flags=re.DOTALL):
						yield s[m.start():m.end()]

		def _parse_bullet_lists(s: str) -> List[str]:
				"""Parse various bullet list formats."""
				items = []
				for line in (s or "").splitlines():
						line = line.strip()
						if not line:
								continue
						
						# Match various bullet formats: -, *, •, numbers
						bullet_match = re.match(r"^([-*•\u2022\u2023\u2043]|\d+[\.\)])\s+(.+)", line)
						if bullet_match:
								item = bullet_match.group(2).strip()
								# Clean up any trailing explanations
								item = re.sub(r"\s*[-–—].*$", "", item)
								item = re.sub(r"\s*[.:].*$", "", item)
								# Remove markdown formatting
								item = re.sub(r"\*\*", "", item)
								item = re.sub(r"\*", "", item)
								if item and len(item) > 1:
										items.append(item)
				return items

		def _postprocess_keywords(candidates: List[str], description_text: str) -> List[str]:
				"""Post-process and validate keywords."""
				out = []
				seen = set()
				
				for kw in candidates:
						kw = _token_clean(kw)
						
						if not _is_valid_form(kw):
								continue
						if not _appears_in_description(kw, description_text):
								continue
						
						key = _normalize_text(kw)
						if key in seen:
								continue
								
						seen.add(key)
						out.append(kw)
						
						if len(out) >= max_kws:
								break
								
				return out

		def _extract_description(text: str) -> str:
				"""Extract the original description from prompt."""
				pre = _before_last_inst(text or "")
				
				# Try to find the description before rules
				patterns = [
						r"Given the description below[^:\n]*[:\n]\s*(.*?)\n\s*\*\*Rules",
						r"Given the description below[^:\n]*[:\n]\s*(.*)",
				]
				
				for pat in patterns:
						m = re.search(pat, pre, flags=re.DOTALL | re.IGNORECASE)
						if m:
								candidate = m.group(1).strip()
								if len(candidate) >= 15:
										return candidate
				
				# Fallback: take last paragraph before rules
				parts = re.split(r"\*\*Rules\*\*", pre, flags=re.IGNORECASE)
				head = parts[0] if parts else pre
				paras = [p.strip() for p in re.split(r"\n{2,}", head) if p.strip()]
				if paras:
						return paras[-1]
						
				return ""

		# ---------- Main Parsing Logic ----------
		if verbose:
				print("=" * 100)
				print(f"Processing Llama response from: {model_id}")
				print("=" * 100)

		# Extract description for validation
		desc_for_validation = input_prompt or ""
		if (not desc_for_validation) or ("[INST]" in desc_for_validation) or ("**Rules**" in desc_for_validation):
				extracted_desc = _extract_description(llm_response or "")
				if extracted_desc:
						desc_for_validation = extracted_desc
						if verbose:
								print(f"Recovered description: {desc_for_validation}")
				else:
						if verbose:
								print("Using provided description as-is.")

		# Get content after last [/INST] tag
		content_after = _after_last_inst(llm_response or "")
		if verbose:
				print(f"Content after [/INST]: {repr(content_after[:200])}...")

		# Clean content
		content_clean = _strip_codeblocks(content_after)

		# Strategy 1: Python List Literals
		if verbose:
				print("\n[STRATEGY 1] Searching for Python lists...")
		
		list_candidates = list(_parse_python_lists(content_after))
		for list_str in reversed(list_candidates):
				try:
						cleaned = list_str.replace("“", '"').replace("”", '"').replace("‘", "'").replace("’", "'")
						parsed = ast.literal_eval(cleaned)
						if isinstance(parsed, list) and all(isinstance(x, str) for x in parsed):
								result = _postprocess_keywords(parsed, desc_for_validation)
								if result:
										if verbose:
												print(f"✓ Found Python list: {result}")
										return result
				except Exception as e:
						if verbose:
								print(f"  List parse failed: {e}")

		# Strategy 2: Bullet Lists
		if verbose:
				print("\n[STRATEGY 2] Searching for bullet lists...")
		
		bullets = _parse_bullet_lists(content_clean)
		if bullets:
				if verbose:
						print(f"  Found {len(bullets)} bullet items")
				result = _postprocess_keywords(bullets, desc_for_validation)
				if result:
						if verbose:
								print(f"✓ Extracted from bullets: {result}")
						return result

		if verbose:
				print("\n❌ No valid keywords extracted")
		
		return None


def should_transition_to_next_phase_complex(
		current_phase: int,
		losses: List[float],
		window: int,
		best_loss: Optional[float],
		best_loss_threshold: float,
		volatility_threshold: float,
		slope_threshold: float,
		pairwise_imp_threshold: float,
		accuracies: Optional[List[float]]=None, # Added optional accuracy list
		accuracy_plateau_threshold: float = 1e-3 # Threshold for accuracy stagnation
	) -> bool:

	print(f"Phase Transition Check over {window} windows @ Phase: {current_phase}".center(120, "-"))

	if len(losses) < window:
		print(f"<!> Insufficient loss data ({len(losses)} < {window}) for phase transition.")
		return False

	# --- Loss Analysis ---
	# Coefficient of Variation = (Standard Deviation / |Mean|) * 100
	last_window_losses = losses[-window:]
	current_loss = last_window_losses[-1]
	mean_loss = np.mean(last_window_losses)
	std_loss = np.std(last_window_losses)
	loss_volatility = (std_loss / abs(mean_loss)) * 100 if mean_loss != 0 else 0.0

	# Calculate Average Pairwise Loss Improvement:
	#    - Computes the difference between each adjacent epoch's loss within the window.
	#    - `loss[i] - loss[i+1]` means a positive value indicates loss DECREASED (improvement).
	loss_pairwise_diffs = [last_window_losses[i] - last_window_losses[i+1] for i in range(len(last_window_losses)-1)]
	#    - Average these differences to get the typical improvement per step in the window.
	loss_pairwise_imp_avg = np.mean(loss_pairwise_diffs) if loss_pairwise_diffs else 0.0

	# Calculate Loss Slope:
	#    - Fits a line to the losses in the window and gets the slope.
	#    - Positive slope means loss is generally increasing (worsening).
	#    - Negative slope means loss is generally decreasing (improving).
	loss_slope = compute_slope(window=last_window_losses) # Use global function

	# Check Closeness to Best Loss:
	#    - Determines if the current loss is already very near the absolute best loss ever recorded.
	#    - Handles the case where best_loss might still be None (early in training).
	close_to_best = best_loss is not None and abs(current_loss - best_loss) < best_loss_threshold

	print(f"Loss Window: {last_window_losses}")
	print(
		f"Current Loss: {current_loss} | "
		f"Best Loss: {best_loss if best_loss is not None else 'N/A'} | "
		f"Close[{current_loss} - {best_loss} < {best_loss_threshold}] ? {close_to_best}"
	)
	print(f"Loss Volatility: {loss_volatility:.2f}% (Threshold: >= {volatility_threshold}%)")
	print(f"Loss Slope: {loss_slope} (Thresh: > {slope_threshold}) [Positive: worsening, Negative: improving]")
	print(f"Avg Pairwise Loss Improvement: {loss_pairwise_imp_avg} (Thresh: < {pairwise_imp_threshold})")

	# --- Accuracy Analysis (Optional) ---
	accuracy_plateau = False
	if accuracies is not None:
		if len(accuracies) >= window:
			last_window_acc = accuracies[-window:]
			# Calculate Average Pairwise Accuracy Improvement:
			#     - `acc[i+1] - acc[i]` means a positive value indicates accuracy INCREASED (improvement).
			acc_pairwise_diffs = [last_window_acc[i+1] - last_window_acc[i] for i in range(len(last_window_acc)-1)]
			acc_pairwise_imp_avg = np.mean(acc_pairwise_diffs) if acc_pairwise_diffs else 0.0
			# Determine Accuracy Plateau: If the average improvement is below the threshold, accuracy has likely stalled.
			accuracy_plateau = acc_pairwise_imp_avg < accuracy_plateau_threshold
			print(f"Accuracy Window: {last_window_acc}")
			print(f"Avg Pairwise Acc Improvement: {acc_pairwise_imp_avg:.5f} (Plateau Thresh: < {accuracy_plateau_threshold}) => Plateau: {accuracy_plateau}")
		else:
			print(f"<!> Insufficient accuracy data ({len(accuracies)} < {window}) for plateau check.")
	# else:
	# 	print("Accuracy data not provided, skipping accuracy plateau check.")

	transition = False
	reasons = []

	# Reason 1: Loss is highly volatile (unstable)
	if loss_volatility >= volatility_threshold:
		transition = True
		reasons.append(f"High loss volatility ({loss_volatility:.2f}%)")

	# Reason 2: Loss trend is worsening (slope > threshold)
	if loss_slope > slope_threshold:
		transition = True
		reasons.append(f"Worsening loss slope ({loss_slope})")

	# Reason 3: Loss improvement has stagnated AND not close to best
	if loss_pairwise_imp_avg < pairwise_imp_threshold and not close_to_best:
		transition = True
		reasons.append(f"<!> Low loss improvement: {loss_pairwise_imp_avg} < {pairwise_imp_threshold} & not close to best")

	# Reason 4: Accuracy has plateaued (if available)
	if accuracy_plateau:
		transition = True
		reasons.append("Accuracy plateau detected")

	if transition:
		print(f"\n==>> PHASE TRANSITION RECOMMENDED from Phase: {current_phase}:\n\t{', '.join(reasons)}\n")
	else:
		print(f"==>> No phase transition required: Stable progress or close to best.\n\tContinue with current phase: {current_phase}.")

	return transition





def handle_phase_transition_complex(
		current_phase: int,
		initial_lr: float,
		initial_wd: float,
		max_phases: int,
		current_loss: float,
		best_loss: Optional[float],
    last_lr: float, # Pass the LR from the previous phase
    last_wd: float, # Pass the WD from the previous phase
	) -> Tuple[int, float, float]:

	# --- 1. Determine Next Phase and Progress ---
	next_phase = current_phase + 1
	# Phase progress as a value from 0.0 (start) to 1.0 (final phase)
	phase_progress = next_phase / max(1, max_phases - 1)

	# --- 2. Calculate Loss Stability Factor ( punish instability) ---
	if best_loss is None or best_loss <= 0:
		loss_stability_factor = 1.0 # Neutral at the very start
	else:
		# If current loss is worse than best, this factor will be > 1.0
		# We will use its inverse to penalize the LR.
		# Clamped for safety.
		loss_ratio = current_loss / best_loss
		loss_stability_factor = 1 / max(1.0, min(loss_ratio, 3.0)) # Penalizes if loss is up to 3x worse

	# --- 3. Calculate New Learning Rate (Compounding Decay) ---
	# We decay the LEARNING RATE based on how far we are into the training.
	# Early phases have small decay, later phases have aggressive decay.
	# This is a smoother version of the 0.75**progress logic.
	lr_decay_factor = 1.0 - (phase_progress * 0.25) # Max decay of 25% per phase
	
	# The new base LR is the *previous* LR decayed by our factors.
	# This creates a compounding effect, essential for late-stage fine-tuning.
	new_lr = last_lr * lr_decay_factor * loss_stability_factor
	
	# Safety net: ensure LR doesn't collapse to zero.
	min_lr_dec = 1e-3
	min_allowable_lr = initial_lr * min_lr_dec
	new_lr = max(new_lr, min_allowable_lr)

	# --- 4. Calculate New Weight Decay (Compounding Increase) ---
	# We increase WEIGHT DECAY based on phase progress.
	# Early phases get a small bump, later phases get a large one.
	wd_increase_factor = 1.0 + (phase_progress * 0.4) # Max increase of 40% per phase
	new_wd = last_wd * wd_increase_factor

	# Safety net: cap the total weight decay.
	max_wd_inc = 10.0
	max_allowable_wd = initial_wd * max_wd_inc # Don't let it exceed 10x the initial value
	new_wd = min(new_wd, max_allowable_wd)

	print("="*100)
	print(f"PHASE TRANSITION: {current_phase} -> {next_phase} (Progress: {phase_progress})")
	print("-"*100)
	print("[Learning Rate Calculation]")
	print(f"  - Previous LR: {last_lr}")
	print(f"  - Loss Stability Factor (1 / (current/best)): {loss_stability_factor}  (penalizes instability)")
	print(f"  - Phase Decay Factor (1 - progress*0.25): {lr_decay_factor}")
	print(f"  - New Calculated LR: {new_lr} (Min allowed: {min_allowable_lr})")
	print("-"*100)
	print("[Weight Decay Calculation]")
	print(f"  - Previous WD: {last_wd}")
	print(f"  - Phase Increase Factor (1 + progress*0.4): {wd_increase_factor}")
	print(f"  - New Calculated WD: {new_wd} (Max allowed: {max_allowable_wd})")
	print("="*100)

	return next_phase, new_lr, new_wd


def compute_ap(
		i: int, 
		correct_mask: torch.Tensor, 
		query_labels: torch.Tensor, 
		class_counts: Optional[torch.Tensor], 
		mode: str, 
		K: int,
	) -> float:
	correct = correct_mask[i]
	if correct.any():
		relevant_positions = torch.where(correct)[0]
		precisions = []
		cumulative_correct = 0
		for pos in relevant_positions:
			cumulative_correct += 1
			precision_at_pos = cumulative_correct / (pos.item() + 1)
			precisions.append(precision_at_pos)
		if mode == "Image-to-Text":
			R = 1
		else:
			R = class_counts[query_labels[i]].item()
		if R > 0:
			return sum(precisions) / min(R, K)
	return 0.0

def handle_phase_transition_old(
		current_phase: int,
		initial_lr: float,
		initial_wd: float,
		max_phases: int,
		window_size: int,
		current_loss: float,
		best_loss: Optional[float],
	) -> Tuple[int, float, float]:

	# --- 1. Calculate Loss Stability Factor ---
	if best_loss is None or best_loss <= 0:
		loss_stability_factor = 1.0
	else:
		loss_stability_factor = min(max(0.5, current_loss / best_loss), 2.0)

	# --- 2. Calculate Window Factor ---
	window_factor = max(0.5, min(1.5, 10 / window_size))

	# --- 3. Determine Next Phase Index and Phase Factor ---
	next_phase = current_phase + 1
	if next_phase >= max_phases:
		next_phase = max_phases - 1
		phase_factor = 0.1
		print(f"<!> Already in final phase ({current_phase}). Applying fixed LR reduction.")
	else:
		phase_progress = next_phase / max(1, max_phases - 1)
		phase_factor = 0.75 ** phase_progress

	# --- 4. Calculate New Learning Rate ---
	new_lr = initial_lr * phase_factor * loss_stability_factor * window_factor
	min_allowable_lr = initial_lr * 1e-3
	new_lr = max(new_lr, min_allowable_lr)

	# --- 5. Calculate New Weight Decay with Dynamic Max Factor ---
	wd_phase_progress = min(1.0, next_phase / max(1, max_phases - 1))

	# Dynamically determine max_wd_increase_factor based on context
	max_wd_increase_factor = 1.0 + (wd_phase_progress * 1.5) + ((1 - loss_stability_factor) * 1.0)

	# Calculate the total possible increase range
	wd_increase_range = initial_wd * (max_wd_increase_factor - 1.0)

	# new weight decay with step-like decreases [linear progression]
	new_wd = initial_wd + (wd_increase_range * wd_phase_progress)

	# Add a maximum cap (which is now redundant but kept for clarity)
	max_allowable_wd = initial_wd * max_wd_increase_factor
	new_wd = min(new_wd, max_allowable_wd)

	print("="*100)
	print(f"Phase Transition Occurred to Phase: {next_phase} from Previous Phase: {current_phase})")
	print(f"Factors -> Loss Stability: {loss_stability_factor}, Window Factor: {window_factor}, Phase Factor: {phase_factor}")
	print(f"=>\tNew LR: {new_lr} (min allowable: {min_allowable_lr})")
	print(f"WD Factors -> Phase Progress: {wd_phase_progress}, Dynamic Max Increase Factor: {max_wd_increase_factor}")
	print(f"=>\tNew WD: {new_wd} (initial: {initial_wd})")
	print("="*100)

	return next_phase, new_lr, new_wd

class HistoricalArchivesMultiLabelDataset(Dataset):
	def __init__(
		self,
		dataset_name: str,
		train: bool,
		data_frame: pd.DataFrame,
		transform,
		memory_threshold_gib: float = 500.0,
		label_dict: dict = None,
		text_augmentation: bool = True
	):
		self.dataset_name = dataset_name
		self.train = train
		self.data_frame = data_frame
		self.images = self.data_frame["img_path"].values
		self.labels = self.data_frame["multimodal_labels"].values
		self.label_dict = label_dict
		self._num_classes = len(label_dict) if label_dict else 0
		self.transform = transform
		self.text_augmentation = text_augmentation
		
		# Initialize caches
		self.image_cache = None
		self.text_cache = [None] * len(self.data_frame)
		
		# Preload if memory allows
		available_memory_gib = psutil.virtual_memory().available / (1024 ** 3)
		if available_memory_gib >= memory_threshold_gib:
			print(f"Available memory ({available_memory_gib:.2f} GiB) exceeds threshold. Preloading...")
			self.image_cache = self._preload_images()
			self._preload_texts()  # Cache tokenized texts
	
	@property
	def unique_labels(self):
		"""Return sorted list of all possible class names"""
		return sorted(self.label_dict.keys()) if self.label_dict else []
	
	def _preload_images(self):
		print(f"Preloading images for {self.dataset_name}...")
		cache = []
		for img_path in tqdm(self.images, desc="Loading images"):
			try:
				img = Image.open(img_path).convert("RGB")
				cache.append(img)
			except Exception as e:
				print(f"ERROR: {img_path}\t{e}")
				cache.append(None)
		print(f"Preloaded {sum(1 for img in cache if img is not None)}/{len(cache)} images")
		return cache
	
	def _preload_texts(self):
		print(f"Preprocessing texts for {self.dataset_name}...")
		for idx in tqdm(range(len(self.labels)), desc="Tokenizing texts"):
			self.text_cache[idx] = self._tokenize_labels(self.labels[idx])
	
	def _tokenize_labels(self, labels_str):
		try:
			labels = ast.literal_eval(labels_str)
			text_desc = self._create_text_description(labels)
			return clip.tokenize(text_desc).squeeze(0)
		except (ValueError, SyntaxError):
			return clip.tokenize("").squeeze(0)
	
	def _create_text_description(self, labels):
		"""Convert list of labels to natural language string"""
		if not labels:
			return ""
				
		if not self.text_augmentation:
			return " ".join(labels)
				
		if len(labels) == 1:
			return labels[0]
		elif len(labels) == 2:
			return f"{labels[0]} and {labels[1]}"
		else:
			return ", ".join(labels[:-1]) + f", and {labels[-1]}"
	
	def _get_label_vector(self, labels_str):
		"""Convert label string to multi-hot vector"""
		try:
			labels = ast.literal_eval(labels_str)
			vector = torch.zeros(self._num_classes, dtype=torch.float32)
			for label in labels:
				if label in self.label_dict:
					vector[self.label_dict[label]] = 1.0
			return vector
		except (ValueError, SyntaxError):
			return torch.zeros(self._num_classes, dtype=torch.float32)
	
	def __len__(self):
		return len(self.data_frame)
	
	def __repr__(self):
		transform_str = f"Transform: {self.transform}\n" if self.transform else ""
		split = 'Train' if self.train else 'Validation'
		cache_status = []
		if self.image_cache: cache_status.append("Images")
		if any(self.text_cache): cache_status.append("Texts")
		cache_str = "Preloaded: " + ", ".join(cache_status) if cache_status else "Not preloaded"
		
		return (
			f"{self.dataset_name}\n"
			f"\tSplit: {split} {self.data_frame.shape}\n"
			f"\tColumns: {list(self.data_frame.columns)}\n"
			f"\tNum classes: {self._num_classes}\n"
			f"\tCache: {cache_str}\n"
			f"{transform_str}"
		)

	def __getitem__(self, idx):
		if self.image_cache is not None:
			image = self.image_cache[idx]
			if image is None:
				raise ValueError(f"Failed to load image at index {idx}")
		else:
			try:
				image = Image.open(self.images[idx]).convert("RGB")
			except Exception as e:
				print(f"ERROR: {self.images[idx]}\t{e}")
				raise
		if self.text_cache[idx] is None:
			self.text_cache[idx] = self._tokenize_labels(self.labels[idx])
		tokenized_text = self.text_cache[idx]
		label_vector = self._get_label_vector(self.labels[idx])
		image_tensor = self.transform(image)
		return image_tensor, tokenized_text, label_vector

def get_single_label_head_torso_tail_samples_old(
		metadata_path, 
		metadata_train_path, 
		metadata_val_path, 
		num_samples_per_segment=5,
		head_threshold = 5000,  # Labels with frequency > 5000
		tail_threshold = 1000,  # Labels with frequency < 1000
		save_path="head_torso_tail_grid.png"
	):
	print(f"Analyzing Label Distribution from {metadata_path}")

	# 1. Load DataFrames
	try:
		df_full = pd.read_csv(metadata_path)
		df_train = pd.read_csv(metadata_train_path)
		df_val = pd.read_csv(metadata_val_path)
	except FileNotFoundError as e:
		print(f"Error loading metadata files: {e}")
		return None, None

	# Use the 'label' column for string labels as used in plotting and potentially queries
	# Use 'label_int' for analysis requiring unique integer counts if necessary,
	# but counts based on string labels from the full dataset match Figure 2.

	# 2. In-depth Analysis of Head/Torso/Tail
	label_counts_full = df_full['label'].value_counts()
	total_unique_labels_full = len(label_counts_full)
	print(f"Total unique labels in full dataset: {total_unique_labels_full}")
	print(f"Label Counts (full dataset): \n{label_counts_full.head(10)}")
	print("...")
	print(f"{label_counts_full.tail(10)}")

	head_labels = label_counts_full[label_counts_full > head_threshold].index.tolist()
	tail_labels = label_counts_full[label_counts_full < tail_threshold].index.tolist()
	torso_labels = label_counts_full[(label_counts_full >= tail_threshold) & (label_counts_full <= head_threshold)].index.tolist()
	print(f"\n--- Distribution Segments (based on full dataset frequency > {head_threshold} (Head), < {tail_threshold} (Tail)) ---")
	print(f"Head Segment ({len(head_labels)} labels): {head_labels[:min(10, len(head_labels))]}...")
	print(f"Torso Segment ({len(torso_labels)} labels): {torso_labels[:min(10, len(torso_labels))]}...")
	print(f"Tail Segment ({len(tail_labels)} labels): {tail_labels[:min(10, len(tail_labels))]}...")

	# 3. Select Samples from Validation Set
	print(f"\n--- Selecting {num_samples_per_segment} Samples from Validation Set for Each Segment ---")
	i2t_queries = []
	t2i_queries = []
	# Get labels actually present in the validation set
	labels_in_val = df_val['label'].unique().tolist()
	# Filter segment labels to include only those present in validation for sampling
	head_labels_in_val = [lbl for lbl in head_labels if lbl in labels_in_val]
	torso_labels_in_val = [lbl for lbl in torso_labels if lbl in labels_in_val]
	tail_labels_in_val = [lbl for lbl in tail_labels if lbl in labels_in_val]

	print(f"Head labels available in validation: {len(head_labels_in_val)}")
	print(f"Torso labels available in validation: {len(torso_labels_in_val)}")
	print(f"Tail labels available in validation: {len(tail_labels_in_val)}")
	
	# Check if enough labels/samples exist for sampling
	if (
		len(head_labels_in_val) < num_samples_per_segment 
		or len(torso_labels_in_val) < num_samples_per_segment
		or len(tail_labels_in_val) < num_samples_per_segment
	):
		print("\nWarning: Not enough unique labels available in validation for one or more segments to select the requested number of samples.")
		# Adjust sampling if not enough labels, but we still need to try to get *some*
		# We'll sample up to the number of available labels/samples
	
	segments = {
		'Head': head_labels_in_val, 
		'Torso': torso_labels_in_val, 
		'Tail': tail_labels_in_val
	}

	# Sample for I2T (Query Image -> Text Labels)
	print("\n--- I2T Query Samples (Image Path + GT Label) ---")
	for segment_name, segment_labels in segments.items():
		if not segment_labels:
			print(f"No {segment_name} labels in validation set. Skipping I2T sampling for this segment.")
			continue
		# Sample *labels* from the segment that are in the validation set
		labels_to_sample_from = random.sample(segment_labels, min(num_samples_per_segment, len(segment_labels)))
		print(f"\nSelected {min(num_samples_per_segment, len(segment_labels))} {segment_name} labels for I2T image sampling:")
		for label in labels_to_sample_from:
			# Get all images with this label in the validation set
			images_for_label = df_val[df_val['label'] == label]['img_path'].tolist()
			if images_for_label:
				# Sample one image path for this label
				sampled_img_path = random.choice(images_for_label)
				i2t_queries.append({'image_path': sampled_img_path, 'label': label, 'segment': segment_name})
				print(f"- Label: '{label}' ({len(images_for_label)} samples in val) -> Image: {sampled_img_path}")
			else:
				print(f"- Warning: No images found for label '{label}' in the validation set for I2T query.")

	# Sample for T2I (Query Label -> Images)
	print("\n--- T2I Query Samples (Label String) ---")
	for segment_name, segment_labels in segments.items():
		if not segment_labels:
			print(f"No {segment_name} labels in validation set. Skipping T2I sampling for this segment.")
			continue
		# Sample *label strings* from the segment that are in the validation set
		labels_to_sample = random.sample(segment_labels, min(num_samples_per_segment, len(segment_labels)))
		print(f"\nSelected {min(num_samples_per_segment, len(segment_labels))} {segment_name} labels for T2I query:")
		for label in labels_to_sample:
			# Check if the label actually exists in the validation set (should be true if sampled from segment_labels_in_val)
			# And ideally, check if there's at least one image for it in the validation set
			if label in df_val['label'].values:
				images_for_label = df_val[df_val['label'] == label]['img_path'].tolist()
				if images_for_label:
					t2i_queries.append({'label': label, 'segment': segment_name})
					print(f"- Label: '{label}' ({len(images_for_label)} samples in val)")
				else:
					print(f"- Warning: Label '{label}' found in val labels, but no images. Skipping T2I query.")
			else:
				print(f"- Warning: Label '{label}' not found in validation set for T2I query. Skipping.") # Should not happen with segment_labels_in_val

	return i2t_queries, t2i_queries

def get_single_label_head_torso_tail_samples_old_composite(
    metadata_path,
    metadata_train_path,
    metadata_val_path,
    num_samples_per_segment=5,
    head_threshold=5000,  # Labels with frequency > 5000
    tail_threshold=1000,  # Labels with frequency < 1000
    save_path="head_torso_tail_grid.png",
    tile_img_h=256,  # Image area height per tile (excl. title text)
    tile_w=256,  # Tile width (fixed so columns align perfectly)
    title_h=26,  # Text area height at top of each tile ("GT: ...")
    left_gutter=70,  # Gutter for rotated row labels
    bg_color="white"
):
    print(f"Analyzing Label Distribution from {metadata_path}")
    # 1) Load metadata
    try:
        df_full = pd.read_csv(metadata_path)
        _ = pd.read_csv(metadata_train_path)  # Not used here, but kept for parity
        df_val = pd.read_csv(metadata_val_path)
    except FileNotFoundError as e:
        print(f"Error loading metadata files: {e}")
        return None, None
    
    # 2) Head / Torso / Tail segmentation from full dataset
    label_counts_full = df_full['label'].value_counts()
    head_labels = label_counts_full[label_counts_full > head_threshold].index.tolist()
    tail_labels = label_counts_full[label_counts_full < tail_threshold].index.tolist()
    torso_labels = label_counts_full[(label_counts_full >= tail_threshold) & (label_counts_full <= head_threshold)].index.tolist()
    # Restrict to labels present in validation set
    labels_in_val = set(df_val['label'].unique().tolist())
    segments = {
        "Head": [lbl for lbl in head_labels if lbl in labels_in_val],
        "Torso": [lbl for lbl in torso_labels if lbl in labels_in_val],
        "Tail": [lbl for lbl in tail_labels if lbl in labels_in_val],
    }
    
    # 3) Sample up to 3 examples per segment for the grid
    # We’ll pick one image path per chosen label (if available)
    i2t_queries = {seg: [] for seg in segments}
    for segment_name, segment_labels in segments.items():
        if not segment_labels:
            continue
        labels_to_sample = random.sample(segment_labels, min(3, len(segment_labels)))
        for label in labels_to_sample:
            imgs = df_val[df_val['label'] == label]['img_path'].tolist()
            if imgs:
                i2t_queries[segment_name].append({"image_path": random.choice(imgs), "label": label})
    
    # 4) Build composite image with PIL (true zero spacing between tiles)
    rows = ["Head", "Torso", "Tail"]
    n_cols = 3
    tile_h_total = title_h + tile_img_h
    canvas_w = left_gutter + n_cols * tile_w
    canvas_h = len(rows) * tile_h_total
    composite = Image.new("RGB", (canvas_w, canvas_h), color=bg_color)
    draw = ImageDraw.Draw(composite)
    
    # Try to pick decent fonts; fall back gracefully
    def load_font(name, size):
        try:
            return ImageFont.truetype(name, size)
        except Exception:
            try:
                return ImageFont.truetype("DejaVuSans.ttf", size)
            except Exception:
                return ImageFont.load_default()
    
    title_font = load_font("DejaVuSansMono.ttf", 12)
    row_font = load_font("DejaVuSans-Bold.ttf", 20)
    segment_colors = {"Head": (214, 39, 40), "Torso": (44, 160, 44), "Tail": (31, 119, 180)}  # Red, Green, Blue-ish
    
    # Helper to paste one tile at exact position with no gaps
    def paste_tile(img_path, label, x0, y0):
        # Make a clean tile background
        tile = Image.new("RGB", (tile_w, tile_h_total), color=bg_color)
        td = ImageDraw.Draw(tile)
        # Draw title text centered in title area
        gt_text = f"GT: {label}"
        if hasattr(title_font, "getbbox"):
            tw, th = title_font.getbbox(gt_text)[2:]
        else:
            tw, th = title_font.getsize(gt_text)
        td.text(((tile_w - tw) // 2, max(0, (title_h - th) // 2)), gt_text, fill=(0, 0, 0), font=title_font)
        # Draw a subtle background for the title area
        td.rectangle([(0, 0), (tile_w, title_h)], outline=(200, 200, 200), width=1)
        # Load image, preserve aspect, fit inside tile_w x tile_img_h
        # Fallback to blank if missing/corrupted
        try:
            if img_path and os.path.exists(img_path):
                img = Image.open(img_path).convert("RGB")
            else:
                img = Image.new("RGB", (tile_w, tile_img_h), color=(230, 230, 230))
        except Exception:
            img = Image.new("RGB", (tile_w, tile_img_h), color=(230, 230, 230))
        # Resize to fit within (tile_w, tile_img_h), keeping aspect ratio
        scale = min(tile_w / img.width, tile_img_h / img.height) if img.width and img.height else 1.0
        new_w = max(1, int(img.width * scale))
        new_h = max(1, int(img.height * scale))
        img = img.resize((new_w, new_h), Image.LANCZOS)
        # Paste centered in the image area
        x_img = (tile_w - new_w) // 2
        y_img = title_h + (tile_img_h - new_h) // 2
        tile.paste(img, (x_img, y_img))
        # Paste tile onto composite at exact pixel location (no spacing)
        composite.paste(tile, (x0, y0))
    
    # Paste grid tiles
    for r, segment_name in enumerate(rows):
        samples = i2t_queries.get(segment_name, [])
        for c in range(n_cols):
            x0 = left_gutter + c * tile_w
            y0 = r * tile_h_total
            if c < len(samples):
                paste_tile(samples[c]["image_path"], samples[c]["label"], x0, y0)
            else:
                # Blank tile (still zero spacing, just empty white background)
                blank = Image.new("RGB", (tile_w, tile_h_total), color=bg_color)
                composite.paste(blank, (x0, y0))
    
    # Draw rotated row label centered vertically in this row, inside left gutter
    for r, segment_name in enumerate(rows):
        row_center_y = r * tile_h_total + tile_h_total // 2
        text = segment_name
        color = segment_colors[segment_name]
        if hasattr(row_font, "getbbox"):
            tw, th = row_font.getbbox(text)[2:]
        else:
            tw, th = row_font.getsize(text)
        # Render rotated text on a small canvas, then paste centered in gutter
        text_img = Image.new("RGBA", (th + 2, tw + 2), (255, 255, 255, 0))
        td2 = ImageDraw.Draw(text_img)
        td2.text((1, 1), text, fill=color + (255,), font=row_font)
        text_rot = text_img.rotate(90, expand=1)
        tx = (left_gutter - text_rot.width) // 2
        ty = row_center_y - text_rot.height // 2
        composite.paste(text_rot, (max(0, tx), max(0, ty)), text_rot)
    
    # Save the composite image
    composite.save(save_path, dpi=(300, 300))
    print(f"Saved 3x3 sample grid to: {save_path}")
    
    # Also return queries similar to before (now organized by segment)
    # Flatten i2t for backward compatibility if needed
    flat_i2t = []
    for seg, lst in i2t_queries.items():
        for it in lst:
            flat_i2t.append({"image_path": it["image_path"], "label": it["label"], "segment": seg})
    # t2i kept minimal (not used in plot)
    t2i_queries = [{"label": it["label"], "segment": seg} for seg, lst in i2t_queries.items() for it in lst]
    return flat_i2t, t2i_queries

def get_single_label_head_torso_tail_samples_composite(
    metadata_path, 
    metadata_train_path, 
    metadata_val_path, 
    num_samples_per_segment=5,
    head_threshold=5000,   # Labels with frequency > 5000
    tail_threshold=1000,   # Labels with frequency < 1000
    save_path="head_torso_tail_grid.png",
    tile_img_h=256,        # image area height per tile (excl. title text)
    tile_w=256,            # tile width (fixed so columns align perfectly)
    title_h=26,            # text area height at top of each tile ("GT: ...")
    left_gutter=70,        # gutter for rotated row labels
    bg_color="white"
):
    print(f"Analyzing Label Distribution from {metadata_path}")

    # 1) Load metadata
    try:
        df_full = pd.read_csv(metadata_path)
        _ = pd.read_csv(metadata_train_path)  # not used here, but kept for parity
        df_val = pd.read_csv(metadata_val_path)
    except FileNotFoundError as e:
        print(f"Error loading metadata files: {e}")
        return None, None

    # 2) Head / Torso / Tail segmentation from full dataset
    label_counts_full = df_full['label'].value_counts()
    head_labels  = label_counts_full[label_counts_full > head_threshold].index.tolist()
    tail_labels  = label_counts_full[label_counts_full < tail_threshold].index.tolist()
    torso_labels = label_counts_full[(label_counts_full >= tail_threshold) & (label_counts_full <= head_threshold)].index.tolist()

    # Restrict to labels present in validation set
    labels_in_val = set(df_val['label'].unique().tolist())
    segments = {
        "Head":  [lbl for lbl in head_labels  if lbl in labels_in_val],
        "Torso": [lbl for lbl in torso_labels if lbl in labels_in_val],
        "Tail":  [lbl for lbl in tail_labels  if lbl in labels_in_val],
    }

    # 3) Sample up to 3 examples per segment for the grid
    #    We’ll pick one image path per chosen label (if available)
    i2t_queries = {seg: [] for seg in segments}
    for segment_name, segment_labels in segments.items():
        if not segment_labels:
            continue
        labels_to_sample = random.sample(segment_labels, min(3, len(segment_labels)))
        for label in labels_to_sample:
            imgs = df_val[df_val['label'] == label]['img_path'].tolist()
            if imgs:
                i2t_queries[segment_name].append({"image_path": random.choice(imgs), "label": label})

    # 4) Build composite image with PIL (true zero spacing between tiles)
    rows = ["Head", "Torso", "Tail"]
    n_cols = 3
    tile_h_total = title_h + tile_img_h
    canvas_w = left_gutter + n_cols * tile_w
    canvas_h = len(rows) * tile_h_total

    composite = Image.new("RGB", (canvas_w, canvas_h), color=bg_color)
    draw = ImageDraw.Draw(composite)

    # Try to pick decent fonts; fall back gracefully
    def load_font(name, size):
        try:
            return ImageFont.truetype(name, size)
        except Exception:
            try:
                return ImageFont.truetype("DejaVuSans.ttf", size)
            except Exception:
                return ImageFont.load_default()

    title_font = load_font("DejaVuSansMono.ttf", 12)
    row_font   = load_font("DejaVuSans-Bold.ttf", 20)

    segment_colors = {"Head": (214, 39, 40), "Torso": (44, 160, 44), "Tail": (31, 119, 180)}  # red/green/blue-ish

    # Helper to paste one tile at exact position with no gaps
    def paste_tile(img_path, label, x0, y0):
        # Make a clean tile background
        tile = Image.new("RGB", (tile_w, tile_h_total), color=bg_color)
        td = ImageDraw.Draw(tile)

        # Draw title text centered in title area
        gt_text = f"GT: {label}"
        if hasattr(title_font, "getbbox"):
            tw, th = title_font.getbbox(gt_text)[2:]
        else:
            tw, th = title_font.getsize(gt_text)
        td.text(((tile_w - tw) // 2, max(0, (title_h - th) // 2)), gt_text, fill=(0, 0, 0), font=title_font)

        # Load image, preserve aspect, fit inside tile_w x tile_img_h
        # Fallback to blank if missing/corrupted
        try:
            if img_path and os.path.exists(img_path):
                img = Image.open(img_path).convert("RGB")
            else:
                img = Image.new("RGB", (tile_w, tile_img_h), color=(230, 230, 230))
        except Exception:
            img = Image.new("RGB", (tile_w, tile_img_h), color=(230, 230, 230))

        # Resize to fit within (tile_w, tile_img_h), keeping aspect ratio
        scale = min(tile_w / img.width, tile_img_h / img.height) if img.width and img.height else 1.0
        new_w = max(1, int(img.width * scale))
        new_h = max(1, int(img.height * scale))
        img = img.resize((new_w, new_h), Image.LANCZOS)

        # Paste centered in the image area
        x_img = (tile_w - new_w) // 2
        y_img = title_h + (tile_img_h - new_h) // 2
        tile.paste(img, (x_img, y_img))

        # Paste tile onto composite at exact pixel location (no spacing)
        composite.paste(tile, (x0, y0))

    # Paste grid tiles
    for r, segment_name in enumerate(rows):
        samples = i2t_queries.get(segment_name, [])
        for c in range(n_cols):
            x0 = left_gutter + c * tile_w
            y0 = r * tile_h_total
            if c < len(samples):
                paste_tile(samples[c]["image_path"], samples[c]["label"], x0, y0)
            else:
                # Blank tile (still zero spacing, just empty white background)
                blank = Image.new("RGB", (tile_w, tile_h_total), color=bg_color)
                composite.paste(blank, (x0, y0))

        # Draw rotated row label centered vertically in this row, inside left gutter
        row_center_y = r * tile_h_total + tile_h_total // 2
        text = segment_name
        color = segment_colors[segment_name]
        if hasattr(row_font, "getbbox"):
            tw, th = row_font.getbbox(text)[2:]
        else:
            tw, th = row_font.getsize(text)
        # Render rotated text on a small canvas, then paste centered in gutter
        text_img = Image.new("RGBA", (th + 2, tw + 2), (255, 255, 255, 0))
        td2 = ImageDraw.Draw(text_img)
        td2.text((1, 1), text, fill=color + (255,), font=row_font)
        text_rot = text_img.rotate(90, expand=1)
        tx = (left_gutter - text_rot.width) // 2
        ty = row_center_y - text_rot.height // 2
        composite.paste(text_rot, (max(0, tx), max(0, ty)), text_rot)

    composite.save(save_path)
    print(f"Saved 3x3 sample grid to: {save_path}")

    # Also return queries similar to before (now organized by segment)
    # Flatten i2t for backward compatibility if needed
    flat_i2t = []
    for seg, lst in i2t_queries.items():
        for it in lst:
            flat_i2t.append({"image_path": it["image_path"], "label": it["label"], "segment": seg})

    # t2i kept minimal (not used in plot)
    t2i_queries = [{"label": it["label"], "segment": seg} for seg, lst in i2t_queries.items() for it in lst]

    return flat_i2t, t2i_queries


##############################################################################################################################
# MediaPipe Language Detector: Not good for short texts:
from mediapipe.tasks import python
language_detector = "language_detector.tflite"
if language_detector not in os.listdir():
	print(f"Downloading {language_detector} [takes a while]...")
	url = f"https://storage.googleapis.com/mediapipe-models/language_detector/language_detector/float32/1/{language_detector}"
	urllib.request.urlretrieve(url, language_detector)
print("Running mediapipe Language Detector on CPU...")
base_options = python.BaseOptions(model_asset_path=language_detector)
options = python.text.LanguageDetectorOptions(base_options=base_options)
detector_model = python.text.LanguageDetector.create_from_options(options)

# FastText: Good for short texts:
import fasttext
FastText_Language_Identification = "lid.176.bin"
if FastText_Language_Identification not in os.listdir():
	print(f"Downloading {FastText_Language_Identification} [takes	a while]...")
	url = f"https://dl.fbaipublicfiles.com/fasttext/supervised-models/{FastText_Language_Identification}"
	urllib.request.urlretrieve(url, FastText_Language_Identification)
print("Loading FastText Language Identification Model...")
ft_model = fasttext.load_model(FastText_Language_Identification)

def is_english(
	text: str, 
	detector_model: fasttext.FastText._FastText=ft_model,
	confidence_threshold: float = 0.4,
	verbose: bool = False,
) -> bool:
	"""
		Detects if text is in English using fasttext 
	"""
	if not text or not text.strip():
		return False
	
	try:
		# Clean text for better detection
		cleaned_text = " ".join(text.split())
		
		# Predict language
		predictions = detector_model.predict(cleaned_text, k=1)
		if verbose:
			print(f"\nchecking if text is in English:")
			print(f"{cleaned_text}") 
			print(f"Predictions: {predictions}")
			print(f"-"*70)
		detected_lang = predictions[0][0].replace('__label__', '')
		confidence = predictions[1][0]
		
		# Check if English with sufficient confidence
		is_en = detected_lang == 'en' and confidence >= confidence_threshold
		
		return is_en
	except Exception as e:
		print(f"Language detection error for text: '{text}'\n{e}")
		return False

def is_english(
		text: str, 
		detector_model: python.text.LanguageDetector=detector_model,
		confidence_threshold: float = 0.3,
		verbose: bool = True,
	) -> bool:
	""" Detects if text is in English using MediaPipe """
	if not text or not text.strip():
		return False
	
	try:
		# Clean text for better detection
		cleaned_text = text.strip().replace('\n', ' ').replace('\r', ' ')
		
		# Detect language
		detection_result = detector_model.detect(cleaned_text)
		if verbose: print(f"Detection result: {detection_result}")
		top_detection = detection_result.detections[0]
		is_en = (top_detection.language_code == 'en' and top_detection.probability >= confidence_threshold)
		return is_en
		
	except Exception as e:
		print(f"Language detection error: {text}\n{e}")
		return False
##############################################################################################################################

@torch.no_grad()
def get_validation_metrics_old(
		model: torch.nn.Module,
		validation_loader: torch.utils.data.DataLoader,
		criterion: torch.nn.Module,
		device: torch.device,
		topK_values: List[int],
		cache_dir: str,
		finetune_strategy: str = None,
		chunk_size: int = 1024,
		verbose: bool = True,
		max_in_batch_samples: Optional[int] = None,
		force_recompute: bool = False,
		embeddings_cache: tuple = None,
		lora_params: Optional[Dict] = None,
		is_training: bool = False,
		model_hash: str = None,
) -> Dict:
		model.eval()
		torch.cuda.empty_cache()
		start_time = time.time()

		if finetune_strategy is None:
				finetune_strategy = "pretrained"

		model_class_name = model.__class__.__name__
		model_arch_name = getattr(model, 'name', 'unknown_arch')
		dataset_name = getattr(validation_loader, 'name', 'unknown_dataset')
		num_workers = getattr(validation_loader, 'num_workers', 'unknown_num_workers')

		try:
				class_names = validation_loader.dataset.dataset.classes
		except AttributeError:
				class_names = validation_loader.dataset.unique_labels

		n_classes = len(class_names)

		cache_file = os.path.join(
				cache_dir,
				f"{dataset_name}_{finetune_strategy}_bs_{validation_loader.batch_size}_nw_{num_workers}_{model_class_name}_{re.sub(r'[/@]', '_', model_arch_name)}_validation_embeddings.pt"
		)
		if model_hash:
				cache_file = cache_file.replace(".pt", f"_{model_hash}.pt")

		# Step 1: In-batch metrics (small subset)
		in_batch_metrics = None
		if max_in_batch_samples is not None:
				if verbose:
						print(f"Computing in-batch metrics with {max_in_batch_samples} samples...")
				in_batch_metrics = compute_direct_in_batch_metrics(
						model=model,
						validation_loader=validation_loader,
						criterion=criterion,
						device=device,
						topK_values=topK_values,
						max_samples=max_in_batch_samples
				)

		# Step 2: Load or compute embeddings
		cache_loaded = False
		if not is_training and embeddings_cache is not None:
				all_image_embeds, _ = embeddings_cache
				all_labels = torch.tensor(
						[validation_loader.dataset.labels_int[i] for i in range(len(validation_loader.dataset))],
						device='cpu'
				)
				cache_loaded = True
				if verbose:
						print("Loaded embeddings from provided cache.")
		elif not is_training and os.path.exists(cache_file) and not force_recompute:
				if verbose:
						print(f"Loading cached embeddings from {cache_file}")
				cached = torch.load(cache_file, map_location='cpu')
				all_image_embeds = cached['image_embeds']
				all_labels = cached['labels']
				cache_loaded = True

		if not cache_loaded or is_training:
			if verbose:
				print("Computing embeddings from scratch...")
			all_image_embeds = []
			all_labels = []
			model = model.to(device)
			model.eval()
			for images, _, labels_indices in tqdm(validation_loader, desc="Encoding images"):
				images = images.to(device, non_blocking=True)
				with torch.autocast(device_type=device.type, dtype=torch.float16 if device.type == 'cuda' else torch.float32):
					image_embeds = model.encode_image(images)
				image_embeds = F.normalize(image_embeds.float(), dim=-1)  # Ensure float32 after normalization
				all_image_embeds.append(image_embeds.cpu())
				all_labels.append(labels_indices.cpu())  # [batch_size] for single-label, [batch_size, num_classes] for multi-label
				# all_labels.extend(labels_indices.cpu().tolist())
			all_image_embeds = torch.cat(all_image_embeds, dim=0)
			all_labels = torch.cat(all_labels, dim=0)  # [num_samples] or [num_samples, num_classes]
			# all_labels = torch.tensor(all_labels, device='cpu')
			if not is_training:
				os.makedirs(cache_dir, exist_ok=True)
				torch.save({'image_embeds': all_image_embeds, 'labels': all_labels}, cache_file)
				if verbose:
					print(f"Saved embeddings to {cache_file}")

		# Step 3: Compute text embeddings
		text_inputs = clip.tokenize(class_names).to(device)
		with torch.autocast(device_type=device.type, dtype=torch.float16 if device.type == 'cuda' else torch.float32):
				class_text_embeds = model.encode_text(text_inputs)
		class_text_embeds = F.normalize(class_text_embeds.float(), dim=-1).cpu()  # Ensure float32 after normalization

		# Step 4: Compute similarity matrices
		device_image_embeds = all_image_embeds.to(device).float()
		device_class_text_embeds = class_text_embeds.to(device).float()
		device_labels = all_labels.to(device)

		i2t_similarity = device_image_embeds @ device_class_text_embeds.T
		t2i_similarity = device_class_text_embeds @ device_image_embeds.T

		# Step 5: Full-set metrics
		full_metrics = compute_full_set_metrics_from_cache(
				i2t_similarity=i2t_similarity,
				t2i_similarity=t2i_similarity,
				labels=device_labels,
				n_classes=n_classes,
				topK_values=topK_values,
				device=device
		)

		# Step 6: Retrieval metrics
		cache_key_base = f"{dataset_name}_{finetune_strategy}_{model_class_name}_{re.sub(r'[/@]', '_', model_arch_name)}"
		if lora_params:
				cache_key_base += f"_lora_rank_{lora_params['lora_rank']}_lora_alpha_{lora_params['lora_alpha']}_lora_dropout_{lora_params['lora_dropout']}"

		img2txt_metrics = compute_retrieval_metrics_from_similarity(
				similarity_matrix=i2t_similarity,
				query_labels=device_labels,
				candidate_labels=torch.arange(n_classes, device=device),
				topK_values=topK_values,
				mode="Image-to-Text",
				cache_dir=cache_dir,
				cache_key=f"{cache_key_base}_img2txt",
				is_training=is_training,
				verbose=verbose,
		)

		class_counts = torch.bincount(device_labels, minlength=n_classes)
		txt2img_metrics = compute_retrieval_metrics_from_similarity(
				similarity_matrix=t2i_similarity,
				query_labels=torch.arange(n_classes, device=device),
				candidate_labels=device_labels,
				topK_values=topK_values,
				mode="Text-to-Image",
				class_counts=class_counts,
				cache_dir=cache_dir,
				cache_key=f"{cache_key_base}_txt2img",
				is_training=is_training,
				verbose=verbose,
		)

		if verbose:
				print(f"Validation evaluation completed in {time.time() - start_time:.2f} sec")

		return {
				"in_batch_metrics": in_batch_metrics,
				"full_metrics": full_metrics,
				"img2txt_metrics": img2txt_metrics,
				"txt2img_metrics": txt2img_metrics
		}

def compute_full_set_metrics_from_cache_old(
		i2t_similarity: torch.Tensor,
		t2i_similarity: torch.Tensor,
		labels: torch.Tensor,
		n_classes: int,
		topK_values: List[int],
		device: str
	) -> Dict:
	# Filter valid K values
	valid_k_values = [k for k in topK_values if k <= n_classes]
	
	# Image-to-text accuracy metrics
	img2txt_preds = torch.argmax(i2t_similarity, dim=1)
	img2txt_acc = (img2txt_preds == labels).float().mean().item()
	
	# Image-to-text top-K accuracy
	img2txt_topk_acc = {}
	for k in valid_k_values:
			topk_indices = i2t_similarity.topk(k, dim=1)[1]
			correct = (topk_indices == labels.unsqueeze(1)).any(dim=1)
			img2txt_topk_acc[k] = correct.float().mean().item()
	
	# Text-to-image top-K accuracy
	txt2img_topk_acc = {}
	for k in topK_values:
			class_correct = 0
			effective_k = min(k, i2t_similarity.size(0))
			
			topk_indices = t2i_similarity.topk(effective_k, dim=1)[1]
			for class_idx in range(n_classes):
					retrieved_labels = labels[topk_indices[class_idx]]
					if class_idx in retrieved_labels:
							class_correct += 1
			
			txt2img_topk_acc[k] = class_correct / n_classes
	
	# Set top-1 text-to-image accuracy
	txt2img_acc = txt2img_topk_acc.get(1, 0.0)
	
	# Compute MRR (Mean Reciprocal Rank)
	ranks = i2t_similarity.argsort(dim=1, descending=True)
	rr_indices = ranks.eq(labels.view(-1, 1)).nonzero(as_tuple=True)[1] + 1
	img2txt_mrr = (1.0 / rr_indices.float()).mean().item()
	
	# Compute cosine similarity (between corresponding image-text pairs)
	# We don't have direct pairs in this context, so using MRR as substitute
	
	# Return metrics in the expected format
	return {
		"img2txt_acc": float(img2txt_acc),
		"txt2img_acc": float(txt2img_acc),
		"img2txt_topk_acc": {str(k): float(v) for k, v in img2txt_topk_acc.items()},
		"txt2img_topk_acc": {str(k): float(v) for k, v in txt2img_topk_acc.items()},
		"mean_reciprocal_rank": float(img2txt_mrr),
		"cosine_similarity": 0.0  # Using placeholder since we don't have direct pairs
	}

def compute_retrieval_metrics_from_similarity_old(
		similarity_matrix: torch.Tensor,
		query_labels: torch.Tensor,
		candidate_labels: torch.Tensor,
		topK_values: List[int],
		mode: str = "Image-to-Text",
		class_counts: Optional[torch.Tensor] = None,
		max_k: Optional[int] = None,
		cache_dir: str = None,
		cache_key: str = None,
		is_training: bool = False,
		verbose: bool = True,
) -> Dict:
		num_queries, num_candidates = similarity_matrix.shape
		device = similarity_matrix.device
		
		# Check cache only if not training
		cache_file = None
		if cache_dir and cache_key and not is_training:
				cache_file = os.path.join(cache_dir, f"{cache_key}_retrieval_metrics.json")
				if os.path.exists(cache_file):
						try:
								if verbose:
										print(f"Loading cached retrieval metrics from {cache_file}")
								with open(cache_file, 'r') as f:
										return json.load(f)
						except Exception as e:
								print(f"Error loading cache: {e}. Computing metrics.")
		
		if verbose:
				print(f"Computing retrieval metrics for {mode} (cache skipped: is_training={is_training})")
		
		if max_k is not None:
				valid_K_values = [K for K in topK_values if K <= max_k]
		else:
				valid_K_values = topK_values
		
		metrics = {"mP": {}, "mAP": {}, "Recall": {}}
		
		all_sorted_indices = torch.argsort(similarity_matrix, dim=1, descending=True)
		
		for K in valid_K_values:
				top_k_indices = all_sorted_indices[:, :K]
				retrieved_labels = candidate_labels[top_k_indices]
				true_labels_expanded = query_labels.unsqueeze(1).expand(-1, K)
				correct_mask = (retrieved_labels == true_labels_expanded)
				
				metrics["mP"][str(K)] = correct_mask.float().mean(dim=1).mean().item()
				
				if mode == "Image-to-Text":
						metrics["Recall"][str(K)] = correct_mask.any(dim=1).float().mean().item()
				else:
						relevant_counts = class_counts[query_labels]
						metrics["Recall"][str(K)] = (correct_mask.sum(dim=1) / relevant_counts.clamp(min=1)).mean().item()
				
				# Vectorized AP
				positions = torch.arange(1, K + 1, device=device).float().unsqueeze(0).expand(num_queries, K)
				cumulative_correct = correct_mask.float().cumsum(dim=1)
				precisions = cumulative_correct / positions
				ap = (precisions * correct_mask.float()).sum(dim=1) / correct_mask.sum(dim=1).clamp(min=1)
				metrics["mAP"][str(K)] = ap.nanmean().item()
		
		# Save to cache only if not training
		if cache_dir and cache_key and not is_training:
				try:
						os.makedirs(cache_dir, exist_ok=True)
						with open(cache_file, 'w') as f:
								json.dump(metrics, f)
						if verbose:
								print(f"Saved metrics to {cache_file}")
				except Exception as e:
						print(f"Warning: Failed to save cache {e}")
		
		return metrics

METADATA_PATTERNS = [
	r'bildetekst \w+',        # Matches 'bildetekst german' and similar
	r'kunststoff \w+',        # Matches photography material descriptions
	r'arkivreferanse \w+',    # Archive references
	r'\w+ pa \d+',            # Reference codes like 'ra pa-1209'
	r'donated \w+',           # Donation information
	r'information received',  # Source information
	r'\w+ association',       # Organization suffixes without context
]

RELEVANT_ENTITY_TYPES = {
	'PERSON',
	'ORG',
	'GPE',
	'LOC',
	'NORP',
	'FAC',
	'EVENT',
	'WORK_OF_ART',
	'PRODUCT',
	'DATE',
	'TIME',
	'MISC',
}

def clean_text(text):
		"""Clean text by removing special characters and excess whitespace"""
		if not isinstance(text, str):
				return ""
		
		# Apply all metadata pattern removals
		for pattern in METADATA_PATTERNS:
				text = re.sub(pattern, '', text)

		# Replace specific patterns often found in metadata
		text = re.sub(r'\[\{.*?\}\]', '', text)  # Remove JSON-like structures
		text = re.sub(r'http\S+', '', text)      # Remove URLs
		text = re.sub(r'\d+\.\d+', '', text)     # Remove floating point numbers
		# Remove non-alphanumeric characters but keep spaces
		text = re.sub(r'[^\w\s]', ' ', text)
		# Replace multiple spaces with a single space
		text = re.sub(r'\s+', ' ', text)
		text = text.strip().lower()

		return text

def get_keywords(
		text: str, 
		sent_model: SentenceTransformer, 
		rake: Rake,
	):
	rake.extract_keywords_from_text(text)
	rake_phrases = [
		phrase 
		for phrase in rake.get_ranked_phrases() 
		if len(phrase.split()) <= 3 and phrase.lower() not in CUSTOM_STOPWORDS
	]

	kw_model = KeyBERT(model=sent_model)	
	keybert_keywords = kw_model.extract_keywords(
		text,
		keyphrase_ngram_range=(1, 3),
		stop_words=list(CUSTOM_STOPWORDS),
		top_n=20,
		use_mmr=True,  # Use Maximal Marginal Relevance for diversity
		diversity=0.7,
	)
	
	# Combine and rank by relevance to text
	all_candidates = list(set(rake_phrases[:15] + [kw[0] for kw in keybert_keywords]))
	if not all_candidates:
		print("No keywords extracted, returning empty list")
		return []

	# Filter and score candidates
	text_embedding = sent_model.encode(text, show_progress_bar=False)
	keyword_embeddings = sent_model.encode(all_candidates, show_progress_bar=False)
	if keyword_embeddings.size == 0 or text_embedding.size == 0:
		print("Empty keyword embeddings, returning empty list")
		return []
	similarities = np.dot(keyword_embeddings, text_embedding) / (np.linalg.norm(keyword_embeddings, axis=1) * np.linalg.norm(text_embedding) + 1e-8)
	
	# Dynamic threshold based on distribution
	threshold = np.percentile(similarities, 70)  # Keep top 30%
	filtered = [
		(cand, sim) 
		for cand, sim in zip(all_candidates, similarities) 
		if sim > threshold and is_likely_english_term(cand)
	]
	
	# Final selection with diversity
	selected = []
	used_words = set()
	for cand, sim in sorted(filtered, key=lambda x: x[1], reverse=True):
		words = set(cand.lower().split())
		overlap = len(words & used_words) / len(words)
		if overlap < 0.4:  # Allow some overlap but not too much
			selected.append(cand)
			used_words.update(words)
	return selected

def combine_and_clean_labels(
		ner_labels: List[str],
		keywords: List[str],
		topic_labels: List[str],
		user_query: Union[str, None],
		text: str,
		sent_model: SentenceTransformer,
		doc_year: Union[float, None] = None,
		relevance_threshold: float = 0.4,
		max_labels: int = 12,
		min_label_length: int = 4,
		semantic_coherence_threshold: float = 0.9
	) -> List[str]:

	def collect_weighted_labels(
			user_terms: List[str],
			ner_labels: List[str],
			keywords: List[str],
			topic_labels: List[str]
	) -> List[Tuple[str, float, str]]:
			weighted = []
			# User terms (high priority)
			for term in user_terms:
					weighted.append((term, 1.0, 'user'))
			# NER labels (favor proper nouns)
			for label in ner_labels:
					if len(label) >= min_label_length:
							weight = 0.9 if label[0].isupper() else 0.7
							weighted.append((label, weight, 'ner'))
			# Keywords (length-based weight)
			for label in keywords:
					if len(label) >= min_label_length:
							weight = 0.6 + 0.1 * len(label.split())
							weighted.append((label, weight, 'keyword'))
			# Topic labels (lowest priority)
			for label in topic_labels:
					if len(label) >= min_label_length:
							weighted.append((label, 0.4, 'topic'))
			return weighted
	def generate_embeddings(labels: List[Tuple[str, float, str]]) -> Tuple[List[str], np.ndarray]:
			label_texts = [lbl for lbl, _, _ in labels]
			if not label_texts:
					return [], np.array([])
			embeddings = sent_model.encode(
					label_texts,
					batch_size=64,
					show_progress_bar=False,
					convert_to_numpy=True
			)
			return label_texts, embeddings
	def perform_semantic_clustering(embeddings: np.ndarray) -> np.ndarray:
			if len(embeddings) <= 2:
					return np.zeros(len(embeddings), dtype=int)
			embeddings = normalize(embeddings, norm='l2', axis=1)
			min_cluster_size = max(2, len(embeddings) // 5)
			clusterer = hdbscan.HDBSCAN(
					min_cluster_size=min_cluster_size,
					min_samples=1,
					metric='euclidean',
					cluster_selection_method='eom'
			)
			return clusterer.fit_predict(embeddings)
	def process_clusters(
		clusters: np.ndarray,
		weighted_labels: List[Tuple[str, float, str]],
		label_to_emb: Dict[str, np.ndarray],
		text_emb: np.ndarray
		) -> List[str]:
		cluster_groups = defaultdict(list)
		for idx, (label, weight, source) in enumerate(weighted_labels):
			cluster_groups[clusters[idx]].append((label, weight, source))
		
		final_labels = []
		for cluster_id, members in cluster_groups.items():
			if cluster_id == -1:
				continue
			scored = []
			for label, weight, source in members:
					source_priority = {'user': 4, 'ner': 3, 'keyword': 2, 'topic': 1}[source]
					length_factor = 1.0 + 0.1 * len(label.split())
					sim = np.dot(label_to_emb[label], text_emb) / (
							np.linalg.norm(label_to_emb[label]) * np.linalg.norm(text_emb) + 1e-8
					)
					score = weight * length_factor * source_priority * (0.5 + 0.5 * sim)
					scored.append((score, label))
			if scored:
					top_score, top_label = max(scored)
					if top_score > relevance_threshold:
							final_labels.append(top_label)
		return final_labels
	def handle_noise_labels(
			clusters: np.ndarray,
			label_texts: List[str],
			embeddings: np.ndarray,
			text_emb: np.ndarray
	) -> List[str]:
			noise_mask = (clusters == -1)
			if not noise_mask.any():
					return []
			noise_labels = [label for label, mask in zip(label_texts, noise_mask) if mask]
			noise_embs = embeddings[noise_mask]
			sims = np.dot(noise_embs, text_emb) / (
					np.linalg.norm(noise_embs, axis=1) * np.linalg.norm(text_emb) + 1e-8
			)
			top_indices = np.argsort(sims)[-2:][::-1]
			return [noise_labels[i] for i in top_indices if sims[i] > relevance_threshold]
	def apply_final_filters(
			candidates: List[str],
			label_to_emb: Dict[str, np.ndarray],
			text_emb: np.ndarray
	) -> List[str]:
			if not candidates:
					return []
			final_embs = np.array([label_to_emb[label] for label in candidates])
			final_sims = np.dot(final_embs, text_emb) / (
					np.linalg.norm(final_embs, axis=1) * np.linalg.norm(text_emb) + 1e-8
			)
			filtered = []
			used_embeddings = []
			for label, sim in sorted(zip(candidates, final_sims), key=lambda x: -x[1]):
					if sim < relevance_threshold:
							continue
					label_emb = label_to_emb[label]
					if any(np.dot(label_emb, used_emb) / (
							np.linalg.norm(label_emb) * np.linalg.norm(used_emb) + 1e-8
					) > semantic_coherence_threshold for used_emb in used_embeddings):
							continue
					if any(fuzz.ratio(label.lower(), kept.lower()) > 90 for kept in filtered):
							continue
					filtered.append(label)
					used_embeddings.append(label_emb)
					if doc_year and not is_year_compatible(label, doc_year):
							filtered.remove(label)
					if len(filtered) >= max_labels:
							break
			return sorted(filtered)
	
	# 1. Parse and clean user query
	user_terms = parse_user_query(user_query)
	# 2. Collect weighted labels with source-based priority
	weighted_labels = collect_weighted_labels(user_terms, ner_labels, keywords, topic_labels)
	if not weighted_labels:
		return []
	# 3. Generate embeddings
	label_texts, embeddings = generate_embeddings(weighted_labels)
	if not embeddings.size:
		return []
	label_to_emb = {lbl: emb for lbl, emb in zip(label_texts, embeddings)}
	text_emb = sent_model.encode(text, show_progress_bar=False)
	# 4. Cluster embeddings
	clusters = perform_semantic_clustering(embeddings)
	# 5. Process clusters
	final_labels = process_clusters(clusters, weighted_labels, label_to_emb, text_emb)
	# 6. Handle noise labels
	final_labels += handle_noise_labels(clusters, label_texts, embeddings, text_emb)
	# 7. Final filtering and deduplication
	final_labels = apply_final_filters(final_labels, label_to_emb, text_emb)
	return final_labels

def balance_label_count(
		image_labels_list,
		text_descriptions,
		sent_model,
		min_labels=1,
		max_labels=12,
		similarity_threshold=0.5
	):
	balanced_labels = []
	
	# Encode text descriptions once
	text_embeds = sent_model.encode(text_descriptions, show_progress_bar=False, convert_to_numpy=True)
	
	for idx, labels in tqdm(enumerate(image_labels_list), total=len(image_labels_list), desc="Label Balancing"):
			text_emb = text_embeds[idx]
			
			# Case 1: Too few labels - generate coherent compounds
			if len(labels) < min_labels:
					compound_labels = []
					if len(labels) >= 2:
							# Encode existing labels
							label_embs = sent_model.encode(labels, show_progress_bar=False, convert_to_numpy=True)
							for i in range(len(labels)):
									for j in range(i+1, len(labels)):
											compound = f"{labels[i]} {labels[j]}"
											if 2 <= len(compound.split()) <= 3:  # 2-3 word compounds
													# Compute similarity of compound to text
													compound_emb = sent_model.encode(compound, show_progress_bar=False)
													similarity = np.dot(compound_emb, text_emb) / (
															np.linalg.norm(compound_emb) * np.linalg.norm(text_emb) + 1e-8
													)
													if similarity > similarity_threshold:
															compound_labels.append(compound)
					
					# Sort compounds by similarity
					if compound_labels:
							compound_embs = sent_model.encode(compound_labels, show_progress_bar=False, convert_to_numpy=True)
							similarities = np.dot(compound_embs, text_emb) / (
									np.linalg.norm(compound_embs, axis=1) * np.linalg.norm(text_emb) + 1e-8
							)
							compound_labels = [compound_labels[i] for i in np.argsort(similarities)[::-1]]
					
					# Add compounds to reach min_labels
					expanded_labels = labels + compound_labels[:min_labels - len(labels)]
					balanced_labels.append(expanded_labels[:min_labels] if len(expanded_labels) >= min_labels else expanded_labels)
			
			# Case 2: Too many labels - prioritize multi-word by relevance
			elif len(labels) > max_labels:
					# Encode labels and compute similarities
					label_embs = sent_model.encode(labels, show_progress_bar=False, convert_to_numpy=True)
					similarities = np.dot(label_embs, text_emb) / (
							np.linalg.norm(label_embs, axis=1) * np.linalg.norm(text_emb) + 1e-8
					)
					
					# Separate multi-word and single-word labels
					multi_word = [(label, sim) for label, sim in zip(labels, similarities) if ' ' in label]
					single_word = [(label, sim) for label, sim in zip(labels, similarities) if ' ' not in label]
					
					# Sort by similarity
					multi_word.sort(key=lambda x: x[1], reverse=True)
					single_word.sort(key=lambda x: x[1], reverse=True)
					
					# Prioritize multi-word, fill with single-word if needed
					selected_labels = [label for label, _ in multi_word[:max_labels]]
					if len(selected_labels) < max_labels:
							selected_labels.extend([label for label, _ in single_word[:max_labels - len(selected_labels)]])
					
					balanced_labels.append(selected_labels)
			
			# Case 3: Good label count - keep as is
			else:
					balanced_labels.append(labels)
	
	return balanced_labels

def get_all_unique_user_queries(df: pd.DataFrame) -> Set[str]:
		"""Collects all unique and cleaned user_query terms from the entire DataFrame."""
		unique_queries = set()
		if 'user_query' in df.columns:
				for query in df['user_query'].fillna('').astype(str):
						if query.strip():
								# Simple cleaning for user query before adding to global pool
								cleaned_query = re.sub(r'[^\w\s\-]', '', query.lower()).strip()
								if cleaned_query and cleaned_query not in CUSTOM_STOPWORDS and len(cleaned_query) > 2:
										unique_queries.add(cleaned_query)
		return unique_queries

def handle_multilingual_labels(labels):
	processed_labels = []
	for label in labels:
		# Skip non-ASCII labels completely
		if not all(ord(char) < 128 for char in label):
			continue
		words = label.split()
		# Single word label
		if len(words) == 1:
			if is_likely_english_term(label) or label[0].isupper():
				processed_labels.append(label)
		# Multi-word label
		else:
			# Keep if all words are likely English or proper nouns
			if all(is_likely_english_term(word) or word[0].isupper() for word in words):
				processed_labels.append(label)
	return processed_labels


def extract_named_entities(
	nlp: pipeline,
	text: str, 
	ft_model: fasttext.FastText._FastText,
	confidence_threshold: float = 0.7,
	) -> List[str]:
	if not text or not isinstance(text, str) or len(text) < 5 or not is_english(text, ft_model):
		return []
	print(text)
	try:
		ner_results = nlp(text)
		print(f"NER results ({len(ner_results)}): {ner_results}")
		entities = []
		seen_entities = set()
		for entity in ner_results:
			if entity.get("score", 0) < confidence_threshold or entity["entity_group"] not in RELEVANT_ENTITY_TYPES:
				continue
			full_entity = entity["word"].strip()
			full_entity = re.sub(r'^(The|A|An)\s+', '', full_entity, flags=re.I)
			full_entity = ' '.join(full_entity.split())
			if len(full_entity) < 3 or full_entity.lower() in CUSTOM_STOPWORDS:
				continue
			if not any(fuzz.ratio(full_entity.lower(), seen.lower()) > 95 for seen in seen_entities):
				normalized = full_entity if full_entity[0].isupper() else full_entity.lower()
				entities.append(normalized)
				seen_entities.add(full_entity.lower())
		try:
			tokens = nlp.tokenizer.tokenize(text)
			tokens = [token.lower() for token in tokens if token.lower() not in CUSTOM_STOPWORDS and len(token) > 2]
			meaningful_bigrams = [
				f"{tokens[i]} {tokens[i+1]}" 
				for i in range(len(tokens)-1) 
				if tokens[i] not in CUSTOM_STOPWORDS 
				and tokens[i+1] not in CUSTOM_STOPWORDS
				and len(tokens[i]) > 2 and len(tokens[i+1]) > 2
				and not any(f"{tokens[i]} {tokens[i+1]}".lower() in e.lower() for e in entities)
			]
			combined = list(set(entities + meaningful_bigrams))
			final_entities = []
			seen = set()
			for entity in sorted(combined, key=len, reverse=True):
				entity_lower = entity.lower()
				if not any(fuzz.ratio(entity_lower, s.lower()) > 95 for s in seen):
					final_entities.append(entity)
					seen.add(entity_lower)
			final_entities = sorted(final_entities)
			print(f"Final entities: {final_entities}")
			return final_entities
		except Exception as tokenize_error:
			print(f"Tokenization warning: {tokenize_error}")
			return sorted(list(set(entities)))
	except Exception as e:
		print(f"<!> NER error: {e} for text: {text}")
		return []


def extract_semantic_topics(
		sent_model: SentenceTransformer,
		ft_model: fasttext.FastText._FastText,
		texts: List[str],
		dataset_dir: str,
		num_workers: int,
		enable_visualizations: bool = False,
	) -> Tuple[List[List[str]], Set[str]]:
	
	vectorizer_model = CountVectorizer(
		ngram_range=(1, 3),
		stop_words=list(CUSTOM_STOPWORDS),
	)
	ctfidf_model = ClassTfidfTransformer(reduce_frequent_words=True)

	representation_model = {
		"KeyBERT": KeyBERTInspired(),
		"MMR": MaximalMarginalRelevance(diversity=0.5),
		# prefer nouns and adjectives
		"POS": PartOfSpeech("en_core_web_sm", pos_patterns=[[{"POS": "NOUN"}, {"POS": "ADJ"}]])
	}
	min_topic_size = max(10, min(20, len(texts)//500))
	print(f"Creating BERTopic model for {len(texts)} texts => min_topic_size: {min_topic_size}")
	topic_model = BERTopic(
		embedding_model=sent_model,
		vectorizer_model=vectorizer_model,
		ctfidf_model=ctfidf_model,
		representation_model=representation_model,
		min_topic_size=min_topic_size,
		calculate_probabilities=True,
		nr_topics="auto",
		verbose=True,
	)
	
	topics, probs = topic_model.fit_transform(texts)
	topic_info = topic_model.get_topic_info()
	print(f"Number of topics: {len(topic_info)}")
	print(topic_info)
	print(f"Unique Topic IDs: {topic_info['Topic'].unique()}")

	filtered_topics = []
	for topic_id in topic_info['Topic'].unique():
		if topic_id == -1:  # Skip outlier topic
			continue
		topic_words = [
			word 
			for word, score in topic_model.get_topic(topic_id) 
			if is_likely_english_term(word) and score > 0.05
		]
		if topic_words:
			filtered_topics.append(topic_words[:15])
	flat_topics = set(word for topic in filtered_topics for word in topic)
	return filtered_topics, flat_topics


def process_text_chunk(nlp, chunk):
	return [extract_named_entities(nlp=nlp, text=text) for text in chunk]

def parallel_relevance_filtering(texts, all_labels, n_processes=None):
	if n_processes is None:
		n_processes = max(1, multiprocessing.cpu_count() - 1)
	
	total_docs = len(texts)
	chunk_size = total_docs // n_processes + (1 if total_docs % n_processes else 0)
	chunks = []
	
	for i in range(0, total_docs, chunk_size):
		end_idx = min(i + chunk_size, total_docs)
		chunks.append((i, end_idx, texts[i:end_idx], all_labels[i:end_idx]))
	
	with multiprocessing.Pool(processes=n_processes) as pool:
		chunk_results = pool.map(process_document_chunk, chunks)
	
	all_results = []
	for chunk in chunk_results:
		all_results.extend(chunk)
	
	return all_results

def get_textual_based_annotation(
		csv_file: str, 
		num_workers: int,
		batch_size: int,
		relevance_threshold: float,
		metadata_fpth: str,
		device: str,
		st_model_name: str,
		ner_model_name: str,
		verbose: bool=True,
		use_parallel: bool=False,
	):
	if verbose:
		print(f"Automatic label extraction from text data".center(160, "-"))
		print(f"Loading metadata from {csv_file}...")
	text_based_annotation_start_time = time.time()
	dataset_dir = os.path.dirname(csv_file)
	
	if verbose:
		print(f"Loading sentence-transformer model: {st_model_name}...")

	sent_model = SentenceTransformer(model_name_or_path=st_model_name, device=device)
	ft_model = fasttext.load_model(FastText_Language_Identification)
	
	if verbose:
		print(f"Loading NER model: {ner_model_name}...")
	nlp = pipeline(
		task="ner", 
		model=AutoModelForTokenClassification.from_pretrained(ner_model_name),
		tokenizer=AutoTokenizer.from_pretrained(ner_model_name), 
		aggregation_strategy="simple",
		device=device,
		batch_size=batch_size,
	)

	dtypes = {
			'doc_id': str, 'id': str, 'label': str, 'title': str,
			'description': str, 'img_url': str, 'enriched_document_description': str,
			'raw_doc_date': str, 'doc_year': float, 'doc_url': str,
			'img_path': str, 'doc_date': str, 'dataset': str, 'date': str,
			'user_query': str,
	}
	
	df = pd.read_csv(
			filepath_or_buffer=csv_file, 
			on_bad_lines='skip',
			dtype=dtypes, 
			low_memory=False,
	)
	if verbose:
		print(f"FULL Dataset {type(df)} {df.shape}\n{list(df.columns)}")
	
	# df['content'] = df['enriched_document_description'].fillna('').astype(str)
	df['content'] = df['enriched_document_description'].fillna('').astype(str)#.apply(preprocess_text)
	# Handle missing 'user_query' column
	if 'user_query' not in df.columns:
		if verbose:
			print("Warning: 'user_query' column missing in DataFrame. Using empty queries.")
		user_queries = [''] * len(df)
	else:
		user_queries = df['user_query'].fillna('').tolist()
	num_samples = df.shape[0]
	
	print(f"Filtering non-English entries for {num_samples} samples")
	t0 = time.time()
	english_mask = df['content'].apply(lambda x: is_english(text=x, ft_model=ft_model, verbose=False))
	english_indices = english_mask[english_mask].index.tolist()
	print(f"{sum(english_mask)} / {len(df)} texts are English [{sum(english_mask)/len(df)*100:.2f}%]")
	print(f"Elapsed_t: {time.time() - t0:.2f} sec")
	
	english_df = df[english_mask].reset_index(drop=True)
	english_texts = english_df['content'].tolist()
	english_queries = [user_queries[i] for i in english_indices]
	per_image_labels = [[] for _ in range(num_samples)]

	if len(english_texts) > 0:
		# Step 1: Topic Modeling
		print("Topic Modeling".center(160, "-"))
		t0 = time.time()
		topics, flat_topic_words = extract_semantic_topics(
			sent_model=sent_model,
			ft_model=ft_model,
			texts=english_texts,
			num_workers=num_workers,
			dataset_dir=dataset_dir,
		)
		print(f"{len(topics)} Topics (clusters) {type(topics)}:\n{[len(tp) for tp in topics]}")
		print(f"Elapsed_t: {time.time()-t0:.2f} sec".center(160, "-"))
		
		# Step 2: Named Entity Recognition
		print("Extracting NER per sample...")
		t0 = time.time()
		if len(english_texts) > 1000 and use_parallel:
			chunk_size = len(english_texts) // num_workers + 1
			chunks = [(english_texts[i:i+chunk_size]) for i in range(0, len(english_texts), chunk_size)]
			print(f"Using {num_workers} processes for NER extraction...")
			with multiprocessing.Pool(processes=num_workers) as pool:
				ner_results = pool.map(process_text_chunk, [(nlp, chunk) for chunk in chunks])
			per_image_ner_labels = []
			for chunk_result in ner_results:
				per_image_ner_labels.extend(chunk_result)
		else:
			per_image_ner_labels = []
			for text in tqdm(english_texts, desc="NER Progress"):
				entities = extract_named_entities(nlp=nlp, text=text, ft_model=ft_model)
				per_image_ner_labels.append(entities)
		print(f"NER done in {time.time() - t0:.1f} sec")
		
		# Step 3: Extract keywords
		print("Extracting keywords per image using KeyBERT...")
		t0 = time.time()
		per_image_keywords = []
		rake = Rake(
			stopwords=list(CUSTOM_STOPWORDS),
			min_length=1,
			max_length=3,
			include_repeated_phrases=False
		)
		for text in tqdm(english_texts, desc="Keyword Extraction"):
			if not is_english(text, ft_model):
				per_image_keywords.append([])
				continue
			keywords = get_keywords(text, sent_model, rake)
			per_image_keywords.append(keywords)
		print(f"Keyword extraction done in {time.time() - t0:.1f} sec")

		# Step 4: Add topic labels
		print("Assigning topic labels per image...")
		t0 = time.time()
		per_image_topic_labels = []
		for text in tqdm(english_texts, desc="Topic Assignment"):
			matching_topics = [word for word in flat_topic_words if word in text.lower() and word not in CUSTOM_STOPWORDS]
			per_image_topic_labels.append(matching_topics)
		print(f"Topic assignment done in {time.time() - t0:.1f} sec")
		
		# Step 5: Combine and clean labels
		print("Combining and cleaning labels...")
		t0 = time.time()
		per_image_combined_labels = []
		for text, query, ner, keywords, topics in tqdm(zip(english_texts, english_queries, per_image_ner_labels, per_image_keywords, per_image_topic_labels), total=len(english_texts), desc="Label Combination"):
			cleaned_labels = combine_and_clean_labels(
				ner_labels=ner, 
				keywords=keywords, 
				topic_labels=topics, 
				user_query=query, 
				text=text, 
				sent_model=sent_model, 
				relevance_threshold=relevance_threshold,
			)
			per_image_combined_labels.append(cleaned_labels)
		print(f"Label combination and cleaning done in {time.time() - t0:.3f} sec")

		# Step 6: Filter by relevance
		print(f"Filtering labels by relevance (thresh: {relevance_threshold})...")
		t0 = time.time()
		if use_parallel:
			print("Using parallel processing for relevance filtering...")
			per_image_relevant_labels = parallel_relevance_filtering(
				texts=english_texts,
				all_labels=per_image_combined_labels,
				n_processes=num_workers,
			)
		else:
			print(f"Using batch processing for textual-based annotation ({batch_size} batches) for relevance filtering (thresh: {relevance_threshold})...")
			per_image_relevant_labels = batch_filter_by_relevance(
				sent_model=sent_model,
				texts=english_texts,
				all_labels_list=per_image_combined_labels,
				threshold=relevance_threshold,
				batch_size=batch_size,
			)
		print(f"Relevance filtering done in {time.time() - t0:.1f} sec")

		# Step 7: Post-process
		print(f"Post-processing of {len(per_image_relevant_labels)} textual labels, deduplication, and semantic categorization...")
		t0 = time.time()
		english_labels = []
		for i, relevant_labels in tqdm(enumerate(per_image_relevant_labels), total=len(per_image_relevant_labels), desc="Post-processing"):
			filtered_labels = handle_multilingual_labels(relevant_labels)
			filtered_labels = deduplicate_labels(filtered_labels)
			categorized = assign_semantic_categories(filtered_labels)
			final_labels = sorted(set(filtered_labels + categorized))
			english_labels.append(final_labels)
		print(f"Post-processing done in {time.time() - t0:.1f} sec")

		print("Balancing label counts...")
		t0 = time.time()
		english_labels = balance_label_count(
			image_labels_list=english_labels, 
			text_descriptions=english_texts, 
			sent_model=sent_model, 
			min_labels=1, 
			max_labels=12,
		)
		print(f"Label balancing done in {time.time() - t0:.3f} sec")
		
		# Transfer results
		for i, orig_idx in enumerate(english_indices):
			if i < len(english_labels):
				per_image_labels[orig_idx] = english_labels[i]
	else:
		print("No English texts found. Returning empty labels for all entries.")
	
	df['textual_based_labels'] = per_image_labels
	df.to_csv(metadata_fpth, index=False)
	
	print(f">> Generated text labels for {sum(1 for labels in per_image_labels if labels)} out of {num_samples} entries")
	print(f"Text-based annotation Elapsed time: {time.time() - text_based_annotation_start_time:.2f} sec".center(160, " "))
	
	return per_image_labels


def batch_filter_by_relevance_old(
		sent_model: SentenceTransformer,
		texts: List[str],
		all_labels_list: List[List[str]],
		threshold: float,
		batch_size: int,
	):
	results = []
	print("Pre-encoding texts embeddings...")
	try:
		text_embeddings = sent_model.encode(
			texts, 
			batch_size=batch_size,
			show_progress_bar=False,
			convert_to_numpy=True
		)
	except torch.cuda.OutOfMemoryError:
		print("CUDA Out of Memory. Fallback to smaller batches for text encoding...")
		text_embeddings = []
		for i in tqdm(range(0, len(texts), batch_size // 2), desc="Encoding texts (small batches)"):
			batch = texts[i:i + batch_size // 2]
			batch_emb = sent_model.encode(batch, convert_to_numpy=True, show_progress_bar=False)
			text_embeddings.extend(batch_emb)
		text_embeddings = np.array(text_embeddings)
	
	# Process labels efficiently
	for i, (text_emb, labels) in enumerate(tqdm(zip(text_embeddings, all_labels_list), total=len(texts), desc="Filtering labels")):
		if not labels:
			results.append([])
			continue
		
		# Dynamic batch size based on number of labels
		label_batch_size = min(len(labels), batch_size)
		if len(labels) > 100:  # Large label sets
			label_batch_size = batch_size // 4
		
		try:
			label_embeddings = sent_model.encode(
				labels, 
				batch_size=label_batch_size,
				show_progress_bar=False,
				convert_to_numpy=True
			)
			similarities = np.dot(label_embeddings, text_emb) / (np.linalg.norm(label_embeddings, axis=1) * np.linalg.norm(text_emb) + 1e-8)			
			relevant_indices = np.where(similarities > threshold)[0]
			results.append([labels[idx] for idx in relevant_indices])
		except Exception as e:
			print(f"Error processing labels for text {i}: {e}")
			results.append([])
	return results

def deduplicate_labels_old(labels):
		"""
		Deduplicate labels based on semantic similarity and substring containment.
		
		Args:
				labels: List of labels
		
		Returns:
				List of deduplicated labels
		"""
		if not labels:
				return []
		
		# Substring and semantic deduplication
		deduplicated = []
		for label in sorted(labels, key=len, reverse=True):
				if not any(
						label in kept_label or kept_label in label or label.lower() == kept_label.lower()
						for kept_label in deduplicated
				):
						deduplicated.append(label)
		
		return sorted(deduplicated)


def clean_old(labels):
		cleaned = set()
		# Predefined list of valid historical non-ASCII terms
		VALID_HISTORICAL_TERMS = {
				"blitzkrieg", "kübelwagen", "wehrmacht", "panzer", "luftwaffe",
				"stuka", "t-34", "afrika korps"
		}
		for label in labels:
				# Normalize the label
				label = label.lower().strip()
				# Remove non-alphanumeric characters except spaces and hyphens
				label = re.sub(r"[^a-z0-9\s\-äöüßñéèêëìíîïçåæœø]", "", label)
				# Skip short labels, stopwords, or invalid labels
				if label in CUSTOM_STOPWORDS or len(label) < 3:
						continue
				# Skip labels that are just numbers
				if label.isdigit():
						continue
				# Skip labels that start with numbers unless they're years (4 digits)
				if label[0].isdigit() and not (len(label) == 4 and label.isdigit()):
						continue
				# Allow non-ASCII labels if proper noun or in valid historical terms
				if not all(ord(char) < 128 for char in label):
						if not (label[0].isupper() or label in VALID_HISTORICAL_TERMS):
								continue
				cleaned.add(label)
		return sorted(cleaned)

def combine_and_clean_labels(
		ner_labels: List[str],
		keywords: List[str],
		topic_labels: List[str],
		user_query: Union[str, None],
		text: str,
		sent_model: SentenceTransformer,
		relevance_threshold: float = 0.35,
		max_labels: int = 15,
		min_label_length: int = 3,
		semantic_coherence_threshold: float = 0.85
	) -> List[str]:
	# -- 1. Advanced User Query Parsing --
	user_terms = parse_user_query(user_query)
	
	# -- 2. Weighted Label Collection with Source Tracking --
	weighted_labels = collect_weighted_labels(
			user_terms,
			ner_labels,
			keywords,
			topic_labels,
			min_label_length
	)
	if not weighted_labels:
		return []

	# -- 3. Semantic Embedding and Clustering --
	label_texts, embeddings = generate_embeddings(weighted_labels, sent_model)
	clusters = perform_semantic_clustering(embeddings)
	
	# -- 4. Cluster Processing and Label Selection --
	label_to_emb = {label: emb for label, emb in zip(label_texts, embeddings)}
	text_emb = sent_model.encode(text, show_progress_bar=False)
	
	final_labels = process_clusters(
		clusters,
		weighted_labels,
		label_texts,
		label_to_emb,
		text_emb,
		relevance_threshold
	)
	
	# -- 5. Noise Processing --
	final_labels += handle_noise_labels(
		clusters,
		label_texts,
		embeddings,
		text_emb,
		relevance_threshold
	)
	
	# -- 6. Final Filtering and Deduplication --
	return apply_final_filters(
		final_labels,
		label_to_emb,
		text_emb,
		relevance_threshold,
		max_labels,
		semantic_coherence_threshold
	)

def parse_user_query(user_query: Union[str, None]) -> List[str]:
	if not user_query or not isinstance(user_query, str):
		return []
	
	try:
		# Try JSON parsing first
		if user_query.strip().startswith('['):
			parsed = json.loads(user_query.replace("'", '"'))
			return [str(t).strip() for t in parsed if str(t).strip()]
		
		# Try common delimiters
		for delim in [';', '|', ',', '\n']:
			if delim in user_query:
				return [t.strip() for t in user_query.split(delim) if t.strip()]
						
		# Fallback to single term
		return [user_query.strip()]
	except:
		return [user_query.strip()]

def collect_weighted_labels(
		user_terms: List[str],
		ner_labels: List[str],
		keywords: List[str],
		topic_labels: List[str],
		min_length: int
	) -> List[Tuple[str, float, str]]:
	"""Create weighted label collection with source-based weighting"""
	weighted = []
	
	# User terms get highest priority
	for term in user_terms:
		if len(term) >= min_length:
			weighted.append((term, 1.0, 'user'))
	
	# NER labels with case-sensitive weighting
	for label in ner_labels:
		if len(label) >= min_length:
			# Higher weight for proper nouns and longer phrases
			weight = 0.9 if label[0].isupper() else 0.7
			weight += 0.05 * min(3, len(label.split()))  # Bonus for multi-word
			weighted.append((label, weight, 'ner'))
	
	# Keywords with length-based weighting
	for label in keywords:
		if len(label) >= min_length:
			words = label.split()
			weight = 0.5 + (0.1 * len(words))  # 0.6 for 2 words, 0.7 for 3 words
			weighted.append((label, weight, 'keyword'))
	
	# Topic labels with base weight
	for label in topic_labels:
		if len(label) >= min_length:
			weighted.append((label, 0.4, 'topic'))

	return weighted

def generate_embeddings(
		weighted_labels: List[Tuple[str, float, str]],
		sent_model
	) -> Tuple[List[str], np.ndarray]:
	label_texts = [label for label, _, _ in weighted_labels]
	
	# Batch processing for efficiency
	batch_size = min(128, len(label_texts))
	embeddings = sent_model.encode(
		label_texts,
		batch_size=batch_size,
		show_progress_bar=False,
		convert_to_numpy=True
	)
	
	return label_texts, embeddings

def perform_semantic_clustering(
		embeddings: np.ndarray,
		min_cluster_size: int = 2,
		min_samples: int = 1
	) -> np.ndarray:
	# Normalize embeddings
	embeddings = normalize(embeddings, norm='l2', axis=1)
	
	# Adjust parameters based on input size
	n_samples = len(embeddings)
	min_cluster_size = min(min_cluster_size, max(2, n_samples // 5))
	min_samples = min(min_samples, max(1, n_samples // 10))
	
	# Handle edge cases
	if n_samples <= 2:
		return np.zeros(n_samples, dtype=int)  # All in one cluster
	
	try:
		clusterer = hdbscan.HDBSCAN(
			min_cluster_size=min_cluster_size,
			min_samples=min_samples,
			metric='euclidean',
			cluster_selection_method='eom',
			prediction_data=True,
			gen_min_span_tree=False  # Disable for small datasets
		)
		return clusterer.fit_predict(embeddings)
	except Exception as e:
		print(f"Clustering warning: {str(e)[:200]}")
		return np.zeros(n_samples, dtype=int)  # Fallback: all noise

def process_clusters(
		clusters: np.ndarray,
		weighted_labels: List[Tuple[str, float, str]],
		label_texts: List[str],
		label_to_emb: Dict[str, np.ndarray],
		text_emb: np.ndarray,
		min_similarity: float
) -> List[str]:
		"""Process clusters to select best representative labels"""
		cluster_groups = defaultdict(list)
		for idx, (label, weight, source) in enumerate(weighted_labels):
				cluster_id = clusters[idx]
				cluster_groups[cluster_id].append((label, weight, source))
		
		final_labels = []
		for cluster_id, members in cluster_groups.items():
				if cluster_id == -1:
						continue  # Noise handled separately
						
				# Score each candidate considering:
				# 1. Original weight
				# 2. Length (prefer multi-word)
				# 3. Source priority (user > ner > keyword > topic)
				# 4. Similarity to document text
				scored = []
				for label, weight, source in members:
						source_priority = {'user': 4, 'ner': 3, 'keyword': 2, 'topic': 1}[source]
						length_factor = 1.0 + 0.1 * len(label.split())
						
						# Calculate similarity to document
						sim = np.dot(label_to_emb[label], text_emb) / (
								np.linalg.norm(label_to_emb[label]) * np.linalg.norm(text_emb) + 1e-8
						)
						
						score = weight * length_factor * source_priority * (0.5 + 0.5 * sim)
						scored.append((score, label))
				
				# Take top scoring label that meets similarity threshold
				if scored:
						top_score, top_label = max(scored)
						if top_score > min_similarity:
								final_labels.append(top_label)
		
		return final_labels

def handle_noise_labels(
		clusters: np.ndarray,
		label_texts: List[str],
		embeddings: np.ndarray,
		text_emb: np.ndarray,
		min_similarity: float,
		max_noise_labels: int = 2
) -> List[str]:
		noise_mask = (clusters == -1)
		if not noise_mask.any():
				return []
		
		noise_labels = [label for label, mask in zip(label_texts, noise_mask) if mask]
		noise_embs = embeddings[noise_mask]
		
		# Normalized cosine similarity
		sims = np.dot(noise_embs, text_emb) / (
				np.linalg.norm(noise_embs, axis=1) * np.linalg.norm(text_emb) + 1e-8
		)
		
		# Get top labels meeting threshold
		top_indices = np.argsort(sims)[-max_noise_labels:][::-1]
		return [
				noise_labels[i] for i in top_indices
				if sims[i] > min_similarity
		]

def apply_final_filters(
		candidates: List[str],
		label_to_emb: Dict[str, np.ndarray],
		text_emb: np.ndarray,
		min_similarity: float,
		max_labels: int,
		semantic_threshold: float
) -> List[str]:
		"""Apply final semantic deduplication and filtering"""
		if not candidates:
				return []
		
		# Recalculate similarities for remaining candidates
		final_embs = np.array([label_to_emb[label] for label in candidates])
		final_sims = np.dot(final_embs, text_emb) / (
				np.linalg.norm(final_embs, axis=1) * np.linalg.norm(text_emb) + 1e-8
		)
		
		# Filter by similarity and remove duplicates
		filtered = []
		used_embeddings = []
		for label, sim in sorted(zip(candidates, final_sims), key=lambda x: -x[1]):
				if sim < min_similarity:
						continue
						
				# Semantic deduplication
				label_emb = label_to_emb[label]
				is_duplicate = False
				for used_emb in used_embeddings:
						similarity = np.dot(label_emb, used_emb) / (
								np.linalg.norm(label_emb) * np.linalg.norm(used_emb) + 1e-8
						)
						if similarity > semantic_threshold:
								is_duplicate = True
								break
								
				if not is_duplicate:
						filtered.append(label)
						used_embeddings.append(label_emb)
						if len(filtered) >= max_labels:
								break
								
		return filtered



def process_category_batch(
		batch_paths, batch_descriptions, batch_indices, df, categories, prompt_embeds,
		category_type, sent_model, processor, model, device, verbose, base_thresholds, sub_batch_size
):
		"""
		Process a batch of images for a specific category type with adaptive thresholding and sparse metadata handling.
		
		Args:
				batch_paths: List of image file paths
				batch_descriptions: List of enriched document descriptions
				batch_indices: List of global indices for the batch
				df: DataFrame with metadata
				categories: List of category strings
				prompt_embeds: Pre-computed prompt embeddings
				category_type: String ('object', 'scene', 'era', 'activity')
				sent_model: SentenceTransformer model
				processor: ALIGN processor
				model: ALIGN model
				device: Torch device
				verbose: Bool for logging
				base_thresholds: Dict of base thresholds per category type
				sub_batch_size: Size of sub-batches for GPU memory management
		
		Returns:
				batch_results: List of lists of selected categories
				batch_scores: List of lists of VLM scores
		"""
		valid_images = []
		valid_indices = []
		valid_descriptions = []
		failed_images = []

		# Handle sparse metadata with fallback to title
		user_queries = df['user_query'].fillna('').iloc[batch_indices].tolist() if 'user_query' in df.columns else [''] * len(batch_indices)
		titles = df['title'].fillna('').iloc[batch_indices].tolist() if 'title' in df.columns else [''] * len(batch_indices)

		# Validate images and descriptions
		for i, path in enumerate(batch_paths):
			try:
				if os.path.exists(path):
					img = Image.open(path).convert('RGB')
					desc = batch_descriptions[i].strip()
					if not desc and user_queries[i].strip():
						desc = user_queries[i]
					if not desc and titles[i].strip():
						desc = titles[i]
					if len(desc.strip()) < 10:
						desc = ""  # Treat as sparse
					valid_images.append(img)
					valid_indices.append(i)
					valid_descriptions.append(desc)
				else:
					failed_images.append(path)
			except Exception as e:
				failed_images.append(path)
				if verbose:
					print(f"Error loading image {path}: {e}")

		if not valid_images:
			if verbose and failed_images:
				print(f"Failed to load {len(failed_images)} images in batch")
			return [[] for _ in range(len(batch_paths))], [[] for _ in range(len(batch_paths))]

		# Add dynamic categories from user_query
		extended_categories = categories.copy()
		new_queries = []
		for query in user_queries:
			if isinstance(query, str) and query.strip() and query not in extended_categories:
				# extended_categories.append(query)
				# new_queries.append(query)
				try:
					# Try to parse as a list
					parsed_query = ast.literal_eval(query) if query.startswith('[') and query.endswith(']') else [query]
					for q in parsed_query:
						if isinstance(q, str) and q.strip() and q not in extended_categories:
							extended_categories.append(q)
							new_queries.append(q)
				except (ValueError, SyntaxError):
					# Treat as single string if parsing fails
					if query not in extended_categories:
						extended_categories.append(query)
						new_queries.append(query)

		# Update prompt embeddings
		extended_prompt_embeds = prompt_embeds
		if new_queries:
			new_prompts = [f"a photo of {q}" for q in new_queries]
			new_embeds = sent_model.encode(new_prompts, device=device, convert_to_tensor=True, show_progress_bar=False)
			extended_prompt_embeds = torch.cat([prompt_embeds, new_embeds], dim=0)

		# Compute text similarities
		text_prompts = [f"a photo of {cat}" for cat in extended_categories]
		with torch.amp.autocast(device_type=device.type, enabled=torch.cuda.is_available()):
			text_embeds = sent_model.encode(valid_descriptions, device=device, convert_to_tensor=True, show_progress_bar=False)
			text_similarities = torch.mm(extended_prompt_embeds, text_embeds.T).cpu().numpy()
			prompt_norms = torch.norm(extended_prompt_embeds, dim=1, keepdim=True)
			text_norms = torch.norm(text_embeds, dim=1, keepdim=True)
			text_similarities = text_similarities / (torch.mm(prompt_norms, text_norms.T).cpu().numpy() + 1e-8)
			model.eval()
			batch_results = [[] for _ in range(len(batch_paths))]
			batch_scores = [[] for _ in range(len(batch_paths))]
			# Process sub-batches
			for sub_idx in range(0, len(valid_images), sub_batch_size):
				sub_end = min(sub_idx + sub_batch_size, len(valid_images))
				sub_images = valid_images[sub_idx:sub_end]
				sub_valid_indices = valid_indices[sub_idx:sub_end]
				inputs = processor(
					text=text_prompts,
					images=sub_images,
					padding="max_length",
					return_tensors="pt",
				).to(device)
				outputs = model(**inputs)
				image_embeds = outputs.image_embeds / outputs.image_embeds.norm(dim=-1, keepdim=True)
				vlm_embeds = outputs.text_embeds / outputs.text_embeds.norm(dim=-1, keepdim=True)
				vlm_similarity = (100.0 * image_embeds @ vlm_embeds.T).softmax(dim=-1).cpu().numpy()
				threshold = base_thresholds[category_type]
				for i, img_idx in enumerate(range(sub_idx, sub_end)):
					batch_idx = sub_valid_indices[i]
					local_img_idx = img_idx - sub_idx
					# Entropy-based threshold adjustment
					img = sub_images[i]
					img_array = np.array(img.convert('L'))
					img_array = resize(img_array, (128, 128), anti_aliasing=True, preserve_range=True).astype(np.uint8)
					entropy = shannon_entropy(img_array)
					complexity_factor = max(0.7, 1.0 - 0.15 * (entropy / 8.0))
					adaptive_threshold = max(0.15, threshold * complexity_factor)
					is_sparse = not valid_descriptions[img_idx].strip()
					for cat_idx, cat in enumerate(extended_categories):
						# Moved text_score computation inside the loop
						text_score = text_similarities[cat_idx, img_idx]
						adjusted_threshold = adaptive_threshold
						if text_score > 0.5:
							adjusted_threshold *= 0.8
						elif text_score < 0.1:
							adjusted_threshold *= 1.2
						vlm_score = vlm_similarity[local_img_idx, cat_idx]
						combined_score = (
							0.5 * vlm_score + 0.5 * text_score if is_sparse
							else vlm_score * (0.8 + 0.2 * text_score)
						)
						if combined_score > adjusted_threshold:
							batch_results[batch_idx].append(cat)
							batch_scores[batch_idx].append(vlm_score)

		return batch_results, batch_scores


def post_process_labels(labels, text_description, sent_model, doc_year, vlm_scores, max_labels=10, similarity_threshold=0.8):
		"""
		Post-process visual labels to remove duplicates, validate temporally, and rank by relevance.
		
		Args:
				labels: List of labels
				text_description: String enriched document description
				sent_model: SentenceTransformer model
				doc_year: Float or int document year
				vlm_scores: List of VLM similarity scores
				max_labels: Maximum number of labels to retain
				similarity_threshold: Cosine similarity threshold for deduplication
		
		Returns:
				List of processed labels
		"""
		if not labels:
				return []
		
		# Validate vlm_scores length
		if len(vlm_scores) != len(labels):
				vlm_scores = vlm_scores + [0.0] * (len(labels) - len(vlm_scores)) if len(vlm_scores) < len(labels) else vlm_scores[:len(labels)]
		
		# Encode labels and text
		label_embs = sent_model.encode(labels, show_progress_bar=False, convert_to_numpy=True)
		text_emb = sent_model.encode(text_description, show_progress_bar=False, convert_to_numpy=True)
		
		# Deduplicate based on semantic similarity
		deduplicated = []
		for i, (label, score) in enumerate(zip(labels, vlm_scores)):
				is_redundant = False
				for kept_label, kept_emb, _ in deduplicated:
						sim = np.dot(label_embs[i], kept_emb) / (np.linalg.norm(label_embs[i]) * np.linalg.norm(kept_emb) + 1e-8)
						if sim > similarity_threshold:
								is_redundant = True
								break
				if not is_redundant:
						deduplicated.append((label, label_embs[i], score))
		
		# Temporal validation
		validated = [
				(label, emb, score)
				for label, emb, score in deduplicated
				if is_year_compatible(label, doc_year)
		]
		
		# Rank by combined VLM and text similarity
		if validated:
				text_sims = np.dot(np.array([emb for _, emb, _ in validated]), text_emb) / (
						np.linalg.norm([emb for _, emb, _ in validated], axis=1) * np.linalg.norm(text_emb) + 1e-8
				)
				combined_scores = [0.6 * vlm_score + 0.4 * text_sim for vlm_score, text_sim in zip(
						[score for _, _, score in validated], text_sims
				)]
				ranked = [label for _, label in sorted(zip(combined_scores, [label for label, _, _ in validated]), reverse=True)]
				return ranked[:max_labels]
		
		return []

def combine_and_clean_labels(
		ner_labels: List[str], 
		keywords: List[str], 
		topic_labels: List[str], 
		user_query: str, 
		text: str, 
		sent_model: SentenceTransformer,
		relevance_threshold: float = 0.35
	):
	
	# Parse user query more robustly
	user_terms = []
	if user_query and isinstance(user_query, str):
		try:
			if user_query.startswith('[') and user_query.endswith(']'):
				parsed = ast.literal_eval(user_query)
				user_terms = [str(term).strip().lower() for term in parsed if str(term).strip()]
			else:
				# Split on common delimiters
				user_terms = [term.strip().lower() for term in re.split(r'[,;|]', user_query) if term.strip()]
		except:
			user_terms = [user_query.strip().lower()]
	
	# Combine all label sources with weights
	weighted_labels = []
	
	# Higher weight for user queries (most reliable)
	for term in user_terms:
		if term and len(term) > 2 and term not in CUSTOM_STOPWORDS:
			weighted_labels.append((term, 1.0, 'user'))
	
	# Medium weight for NER (reliable entities)
	for label in ner_labels:
		if label and len(label) > 2:
			weighted_labels.append((label, 0.8, 'ner'))
	
	# Lower weight for keywords and topics
	for label in keywords:
		if label and len(label) > 2:
			weighted_labels.append((label, 0.6, 'keyword'))
	
	for label in topic_labels:
		if label and len(label) > 2:
			weighted_labels.append((label, 0.4, 'topic'))
	
	if not weighted_labels:
		return []
	
	# Semantic clustering to group similar labels
	labels_only = [label for label, _, _ in weighted_labels]
	label_embeddings = sent_model.encode(labels_only, show_progress_bar=False)
	text_embedding = sent_model.encode(text, show_progress_bar=False)
	
	# Calculate relevance to original text
	relevance_scores = np.dot(label_embeddings, text_embedding) / (np.linalg.norm(label_embeddings, axis=1) * np.linalg.norm(text_embedding) + 1e-8)
	
	# Filter by relevance and deduplicate semantically
	final_labels = []
	used_embeddings = []
	
	# Sort by combined score (weight * relevance)
	combined_scores = [
		(label, weight * relevance_scores[i], source) 
		for i, (label, weight, source) in enumerate(weighted_labels)
	]
	combined_scores.sort(key=lambda x: x[1], reverse=True)
	
	for label, score, source in combined_scores:
		if score < relevance_threshold:
			continue

		# Check semantic similarity with already selected labels
		label_emb = sent_model.encode(label, show_progress_bar=False)
		is_redundant = False
		
		for used_emb in used_embeddings:
			similarity = np.dot(label_emb, used_emb) / (np.linalg.norm(label_emb) * np.linalg.norm(used_emb) + 1e-8)
			if similarity > 0.85:  # High similarity threshold
				is_redundant = True
				break
		
		if not is_redundant:
			final_labels.append(label)
			used_embeddings.append(label_emb)
	
	return final_labels



def density_based_parameters(embeddings, n_neighbors=15):
		"""Determine parameters based on local density"""
		# Compute nearest neighbors distances
		nbrs = NearestNeighbors(n_neighbors=n_neighbors).fit(embeddings)
		distances, _ = nbrs.kneighbors(embeddings)
		
		# Estimate density
		kth_distances = distances[:, -1]
		density = 1.0 / (kth_distances + 1e-8)
		
		# Use percentiles of density to determine parameters
		min_cluster_size = int(np.percentile(density, 75) * len(embeddings) / 100)
		min_samples = int(np.percentile(density, 50) * len(embeddings) / 100)
		
		# Ensure reasonable bounds
		min_cluster_size = max(10, min(min_cluster_size, len(embeddings)//10))
		min_samples = max(5, min(min_samples, min_cluster_size//2))
		
		return min_cluster_size, min_samples

def find_knee_point(embeddings, max_size=300):
		"""Find knee point in k-distance graph"""
		# Sample a subset for efficiency
		sample_size = min(5000, len(embeddings))
		sample = embeddings[np.random.choice(len(embeddings), sample_size, replace=False)]
		
		# Compute k-nearest neighbors distances
		n_neighbors = min(15, sample_size-1)
		knn = NearestNeighbors(n_neighbors=n_neighbors)
		knn.fit(sample)
		distances, _ = knn.kneighbors(sample)
		
		# Sort distances
		k_distances = np.sort(distances[:, -1])[::-1]
		
		# Find knee point
		kneedle = KneeLocator(
				range(len(k_distances)),
				k_distances,
				curve='convex',
				direction='decreasing'
		)
		
		return max(2, int(kneedle.knee * len(embeddings) / sample_size))

def find_optimal_min_cluster_size(embeddings, dataset_size, max_clusters=50):
		"""Find optimal min_cluster_size using silhouette analysis"""
		candidate_sizes = [
				int(np.sqrt(dataset_size)),  # Current approach
				int(np.log(dataset_size)**2),  # Log-based
				100, 150, 200, 250,  # Common values
				int(dataset_size**0.4),  # Alternative power law
		]
		
		best_score = -1
		best_size = candidate_sizes[0]
		
		for size in sorted(set(candidate_sizes)):
				if size < 2:
						continue
						
				# Cap at reasonable max clusters
				if dataset_size / size > max_clusters:
						continue
						
				clusterer = hdbscan.HDBSCAN(
						min_cluster_size=size,
						min_samples=max(1, int(size/2)),
						cluster_selection_method='leaf',
						metric='euclidean'
				)
				labels = clusterer.fit_predict(embeddings)
				
				# Only calculate silhouette score if we have multiple clusters
				n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
				if n_clusters > 1:
						sample_size = min(10000, len(embeddings))
						sample_indices = np.random.choice(len(embeddings), sample_size, replace=False)
						score = silhouette_score(embeddings[sample_indices], labels[sample_indices])
						
						if score > best_score:
								best_score = score
								best_size = size
		
		return best_size

def get_hdbscan_parameters(
		embeddings, 
		use_static=False, 
		minimum_cap=10,
		percentage=None,
	):
	print(f"get hdbscan parameters for embeddings {embeddings.shape}...".center(160, "-"))
	if use_static:
			return 100, 10
	num_samples, num_embeddings = embeddings.shape
	# Method 1: Silhouette-based
	silhouette_size = find_optimal_min_cluster_size(embeddings, num_samples)
	
	# Method 2: Knee point detection
	knee_size = find_knee_point(embeddings)
	
	# Method 3: Density-based
	density_size, density_samples = density_based_parameters(embeddings)
	
	# Dynamically set percentage based on dataset size
	if num_samples < 5000:
			percentage = 0.005  # 0.5% for small datasets
	elif num_samples < 50000:
			percentage = 0.0007  # 0.07% for medium datasets (increased from 0.0005)
	else:
			percentage = 0.0003  # 0.03% for large datasets
	
	percentage_size = max(minimum_cap, int(num_samples * percentage))
	# Combine results (for logging)
	suggestions = [
			silhouette_size,
			knee_size,
			density_size,
			percentage_size,
			int(np.sqrt(num_samples) // 2),
			int(np.sqrt(num_samples) / 2),
			int(np.log(num_samples)**2),
			int(np.log(num_samples)**3),
			50, 70, 80, 100, 120,
	]
	print(f"Suggestions: {suggestions}")
	
	# Remove outliers (for logging)
	q25, q75 = np.percentile(suggestions, [25, 75])
	iqr = q75 - q25
	print(f"q25: {q25}, q75: {q75}, iqr: {iqr}")
	filtered = [x for x in suggestions if (x >= q25 - 2*iqr) and (x <= q75 + 2*iqr)]
	print(f"Filtered: {filtered} median: {np.median(filtered)} min: {min(filtered)} max: {max(filtered)} mean: {np.mean(filtered)}")
	
	# Use percentage-based size directly
	min_cluster_size = percentage_size
	
	# Adjust min_samples to scale with min_cluster_size
	min_samples = max(3, int(min_cluster_size * 0.1))  # 10% of min_cluster_size, min 3
	
	# Log expected number of clusters
	expected_clusters = num_samples / min_cluster_size
	print(f"Expected number of clusters: {expected_clusters:.0f}")
	
	return min_cluster_size, min_samples

def extract_semantic_topics_old(
		sent_model: SentenceTransformer,
		ft_model: fasttext.FastText._FastText,
		texts: List[str],
		dataset_dir: str,
		num_workers: int,
		enable_visualizations: bool = True,
	) -> Tuple[List[List[str]], Set[str]]:

	# Generate embeddings
	kw_model = KeyBERT(model=sent_model)
	dataset_size = len(texts)
	sentence_transformer_name = sent_model._first_module().auto_model.config._name_or_path.replace(r"/", "_") # 'sentence-transformers_all-mpnet-base-v2'
	emb_fpth = os.path.join(dataset_dir, f'{sentence_transformer_name}_embeddings_{dataset_size}_samples.gz')
	t0 = time.time()
	try:
		embeddings = load_pickle(fpath=emb_fpth)
	except Exception as e:
		print(e)
		print(f"Generating Text embeddings for {len(texts)} texts [might take a while]...")
		embeddings = sent_model.encode(texts, show_progress_bar=True)
		save_pickle(pkl=embeddings, fname=emb_fpth)

	print(f"Raw Embeddings: {embeddings.shape} generated in {time.time() - t0:.2f} sec")
	small_dataset_sample_size = min(5000, dataset_size)
	t0 = time.time()
	if dataset_size < small_dataset_sample_size:
		print("Dataset is small, using KMeans for clustering...")
		kmeans = KMeans(n_clusters=min(10, max(2, int(np.sqrt(dataset_size)))), random_state=42)
		labels = kmeans.fit_predict(embeddings)
	else:
		print(f"Dataset is large: {dataset_size} samples => HDBSCAN clustering...")
		min_cluster_size, min_samples = get_hdbscan_parameters(
			embeddings=embeddings,
			use_static=False,
		)
		# Check for high noise in a sample of the data
		print(f"Checking for high noise in a sample of the data...")
		sample_size = small_dataset_sample_size
		sample_indices = np.random.choice(dataset_size, sample_size, replace=False)
		sample_embeddings = embeddings[sample_indices]
		sample_clusterer = hdbscan.HDBSCAN(
			min_cluster_size=min_cluster_size,
			min_samples=min_samples,
			cluster_selection_method='eom',
			metric='euclidean',
		)
		sample_labels = sample_clusterer.fit_predict(sample_embeddings)
		noise_ratio = np.sum(sample_labels == -1) / sample_size
		print(f"Initial noise ratio ({sample_size} samples): {noise_ratio:.2%}")
		if noise_ratio > 0.3:  # Threshold for applying UMAP
			print(f"High noise detected ({noise_ratio:.2%}), applying UMAP preprocessing...")
			# UMAP embedding:
			print(f"Reducing embeddings: {embeddings.shape} to 50D for clustering using UMAP...")
			umap_reducer = umap.UMAP(
				n_neighbors=5,
				min_dist=0.1,
				densmap=True,
				spread=1.0,
				n_components=50, 
				random_state=42, 
				metric='cosine',
				n_jobs=num_workers,
			)
			embeddings = umap_reducer.fit_transform(embeddings)
			print(f"UMAP embedding {embeddings.shape} generated in {time.time() - t0:.2f} sec")
		print(f"Clustering embeddings {embeddings.shape} into topics with HDBSCAN...")
		cluster_selection_method = 'eom' if dataset_size < 50000 else 'leaf'
		print(f"min_cluster_size: {min_cluster_size}, min_samples: {min_samples}, cluster_selection_method(dataset_size: {dataset_size}): {cluster_selection_method}")
		clusterer = hdbscan.HDBSCAN(
			alpha=1.0,
			min_cluster_size=min_cluster_size,
			min_samples=min_samples,
			algorithm='best',
			metric='euclidean',
			cluster_selection_method=cluster_selection_method,
			core_dist_n_jobs=num_workers,
		)
		labels = clusterer.fit_predict(embeddings)

	n_clusters = len(set(labels)) - (1 if -1 in labels else 0)  # Exclude noise points (-1)
	print(f">>>> Found {n_clusters} clusters (excluding noise points) in {time.time() - t0:.2f} sec")
	print(f"Cluster Noise (-1) contains: {np.sum(labels == -1)} samples, [{np.sum(labels == -1) / len(labels) * 100:.2f}%]")

	# Visualization 1: Cluster Distribution Bar Plot (Before Merging)
	if enable_visualizations:
		topic_counts = Counter(labels)
		plt.figure(figsize=(16, 7))
		bars = plt.bar(range(len(topic_counts)), [topic_counts[i] for i in sorted(topic_counts.keys())], color='#3785e6', label='Before Merging')
		plt.title('Sample Distribution Across Clusters (Before Merging) [Noise included]')
		plt.xlabel('Cluster ID')
		plt.ylabel('Number of Documents')
		plt.xticks(range(len(topic_counts)), labels=sorted(topic_counts.keys()), fontsize=8, va='center', ha='center', rotation=90)
		for bar in bars:
			yval = bar.get_height()
			plt.text(bar.get_x() + bar.get_width()/2, yval + 0.7, int(yval), ha='center', va='bottom', fontsize=7, color='#16171a')
		plt.legend()
		plt.savefig(os.path.join(dataset_dir, f'topic_distribution_before_merging_{n_clusters}_clusters.png'), bbox_inches='tight')
		plt.close()

	# # Visualization 2: Interactive UMAP Scatter Plot with Plotly
	# if enable_visualizations:
	# 	print(f"UMAP reducing embeddings: {embeddings.shape}")
	# 	umap_reducer = umap.UMAP(
	# 		n_neighbors=15,
	# 		min_dist=0.1,
	# 		densmap=True,
	# 		spread=1.0,
	# 		n_components=2, 
	# 		random_state=42, 
	# 		metric='cosine',
	# 	)
	# 	emb_umap = umap_reducer.fit_transform(embeddings)

	# 	centroids = np.zeros((n_clusters, 2))
	# 	for i in range(n_clusters):
	# 		cluster_points = emb_umap[labels == i]
	# 		if len(cluster_points) > 0:
	# 			centroids[i] = np.mean(cluster_points, axis=0)
	# 	distances = np.array([np.linalg.norm(emb_umap[i] - centroids[labels[i]]) if labels[i] != -1 else 0 for i in range(len(texts))])
	# 	outliers = distances > (np.mean(distances[distances > 0]) + 2 * np.std(distances[distances > 0])) if distances[distances > 0].size > 0 else np.zeros(len(texts), dtype=bool)
	# 	df_plot = pd.DataFrame({
	# 		'UMAP1': emb_umap[:, 0],
	# 		'UMAP2': emb_umap[:, 1],
	# 		'Cluster': [f'Cluster {l}' if l != -1 else 'Noise' for l in labels],
	# 		'Text': [text[:100] + '...' if len(text) > 100 else text for text in texts],
	# 		'Distance_to_Centroid': distances,
	# 		'Outlier': ['Yes' if o else 'No' for o in outliers]
	# 	})
	# 	fig = px.scatter(
	# 		df_plot,
	# 		x='UMAP1',
	# 		y='UMAP2',
	# 		color='Cluster',
	# 		symbol='Outlier',
	# 		hover_data=['Text', 'Distance_to_Centroid'],
	# 		title=f'Interactive UMAP Visualization of Text Embeddings for {dataset_size} Texts into {n_clusters} Cluster'
	# 	)
	# 	fig.add_trace(go.Scatter(
	# 		x=centroids[:, 0],
	# 		y=centroids[:, 1],
	# 		mode='markers+text',
	# 		marker=dict(size=15, symbol='x', color='#000000'),
	# 		text=[f'Centroid {i}' for i in range(n_clusters)],
	# 		textposition='top center',
	# 		name='Centroids'
	# 	))
	# 	fig.write_html(os.path.join(dataset_dir, 'umap_cluster_visualization_interactive.html'))

	# Collect phrases for each cluster
	print("Extracting keywords for each cluster using KeyBERT...")
	
	t0 = time.time()
	cluster_phrases = defaultdict(Counter)
	cluster_text_counts = defaultdict(int)
	phrase_filter_log = {'total_phrases': 0, 'stopword_filtered': 0, 'length_filtered': 0}
	for i, (text, label) in tqdm(enumerate(zip(texts, labels)), total=len(texts), desc="Keywords Extraction Progress"):
		if label == -1:  # Skip noise points
			continue
		phrases = kw_model.extract_keywords(
			text,
			keyphrase_ngram_range=(1, 3),
			stop_words="english",
			top_n=15 if len(text.split()) > 100 else 5,
			diversity=0.7,
		)
		# print(phrases)
		phrase_filter_log['total_phrases'] += len(phrases)
		# Filter phrases
		valid_phrases = []
		for phrase, _ in phrases:  # Ignore KeyBERT scores for now
			words = phrase.split()
			stopword_count = sum(1 for word in words if word in CUSTOM_STOPWORDS)
			# Relaxed stopword filter: allow <=70% stopwords
			if stopword_count / len(words) > 0.7:
				phrase_filter_log['stopword_filtered'] += 1
				continue
			valid_phrases.append(phrase)
		
		# Normalize phrases to reduce repetition
		normalized_phrases = []
		seen_phrases = set()
		for phrase in valid_phrases:
			# Remove consecutive duplicate words
			words = phrase.split()
			normalized = " ".join(word for i, word in enumerate(words) if i == 0 or word != words[i-1])
			# Ensure normalized phrase is unique and meets length requirement
			if len(normalized.split()) >= 1 and normalized not in seen_phrases:
				normalized_phrases.append(normalized)
				seen_phrases.add(normalized)
			else:
				phrase_filter_log['length_filtered'] += 1
		
		if not normalized_phrases:
			print(f"Text {i} has no valid phrases: {text}")
		else:
			cluster_phrases[label].update(normalized_phrases)
		cluster_text_counts[label] += 1
	print(f"Phrase collection done in {time.time() - t0:.2f} sec")

	# Visualization 3: Phrase Retention Histogram
	if enable_visualizations:
		print("Phrase Retention Histogram")
		plt.figure(figsize=(12, 6))
		plt.bar(
			['Total Phrases', 'Stopword Filtered', 'Length Filtered'], 
			[phrase_filter_log['total_phrases'], 
			phrase_filter_log['stopword_filtered'], 
			phrase_filter_log['length_filtered']],
			color=['#005dcf', '#df7272', '#8dfc8d']
		)
		for i, val in enumerate([phrase_filter_log['total_phrases'], phrase_filter_log['stopword_filtered'], phrase_filter_log['length_filtered']]):
			plt.text(i, val + 0.5, str(val), ha='center', va='bottom')
		plt.title('Phrase Retention After Filtering')
		plt.ylabel('Number of Phrases')
		plt.savefig(os.path.join(dataset_dir, 'phrase_retention_histogram.png'), bbox_inches='tight')
		plt.close()
	
	# Extract initial topics with diversity scoring
	topics_before_merging = []
	term_counts_per_cluster = []
	for label, counter in cluster_phrases.items():
		if not counter:
			print(f"Warning: Topic {label} has no phrases.")
		# Score phrases with diversity bonus
		phrase_scores = []
		top_k_words = max(10, len(counter) // 15)
		# print(f"Topic {label}: {len(counter)} phrases, Selecting Top-{top_k_words}")
		seen_words = set()
		for phrase, count in counter.items():
			words = set(phrase.split())
			diversity_bonus = sum(1 for word in words if word not in seen_words)
			score = count * (1 + 0.1 * len(words) + 0.7 * diversity_bonus)
			phrase_scores.append((phrase, count, score))
			seen_words.update(words)
		phrase_scores.sort(key=lambda x: x[2], reverse=True)
		selected_phrases = []
		seen_words = set()
		for phrase, count, score in phrase_scores[:top_k_words * 2]:
			words = set(phrase.split())
			if any(words.issubset(set(p.split())) and counter[p] > count * 2 for p in selected_phrases):
				continue
			selected_phrases.append(phrase)
			seen_words.update(words)
		topics_before_merging.append(selected_phrases[:top_k_words])
		term_counts_per_cluster.append(len(counter))
	if not any(topics_before_merging):
		print("Error: No valid phrases found in any topics.")
		return [], set()
	
	# Calculate topic similarities
	print("Calculating topic similarities for merging [cosine similarity]...")
	similarity_matrix = np.zeros((len(topics_before_merging), len(topics_before_merging)))
	word_to_embedding = {}
	all_words = list(set(word for topic in topics_before_merging for word in topic if word))
	if all_words:
		word_embeddings = sent_model.encode(all_words, show_progress_bar=True)
		print(f"Word embeddings shape: {word_embeddings.shape}")
		for i, word in enumerate(all_words):
			word_to_embedding[word] = word_embeddings[i]
	else:
		print("Warning: No words available for topic embeddings.")

	topic_embeddings = []
	for topic in topics_before_merging:
		topic_embs = [word_to_embedding[word] for word in topic if word in word_to_embedding]
		topic_emb = np.mean(topic_embs, axis=0) if topic_embs else np.zeros(word_embeddings.shape[1])
		topic_embeddings.append(topic_emb)
	for i in range(len(topics_before_merging)):
		for j in range(i + 1, len(topics_before_merging)):
			sim = util.cos_sim([topic_embeddings[i]], [topic_embeddings[j]])[0][0].item()
			similarity_matrix[i, j] = sim
			similarity_matrix[j, i] = sim

	# Visualization 4: Phrase Co-Occurrence Network for Each Topic [before merging]
	if enable_visualizations:
		print(f"Generating co-occurrence networks for {len(topics_before_merging)} topics [before merging]...")
		for label, topic_phrases in enumerate(topics_before_merging):
			if not topic_phrases:
				# print(f"Skipping Topic {label}: No phrases available.")
				continue
			# Select top 10 phrases by frequency to reduce clutter
			counter = cluster_phrases[label]
			phrase_freq = {phrase: counter[phrase] for phrase in topic_phrases if phrase in counter}
			top_phrases = sorted(phrase_freq.items(), key=lambda x: x[1], reverse=True)[:10]
			top_phrases = [phrase for phrase, _ in top_phrases]
			if not top_phrases:
				# print(f"Skipping Topic {label}: No phrases after filtering.")
				continue
			cluster_texts = [texts[i] for i, l in enumerate(labels) if l == label and is_english(texts[i], ft_model)]
			if not cluster_texts:
				# print(f"Skipping Topic {label}: No valid texts for co-occurrence.")
				continue
			phrase_set = set(top_phrases)
			cooc_matrix = defaultdict(int)
			for text in cluster_texts:
				phrases = kw_model.extract_keywords(
					text,
					keyphrase_ngram_range=(1, 3),
					stop_words="english",
					top_n=15 if len(text.split()) > 100 else 5,
					diversity=0.7,
				)
				valid_phrases = []
				seen_phrases = set()
				for phrase, _ in phrases:
					words = phrase.split()
					stopword_count = sum(1 for w in words if w in CUSTOM_STOPWORDS)
					if stopword_count / len(words) > 0.6 or len(words) < 2:
						continue
					normalized = " ".join(word for i, word in enumerate(words) if i == 0 or word != words[i-1])
					if len(normalized.split()) >= 2 and normalized not in seen_phrases:
						valid_phrases.append(normalized)
						seen_phrases.add(normalized)
				text_phrases = set(valid_phrases).intersection(phrase_set)
				for p1 in text_phrases:
					for p2 in text_phrases:
						if p1 < p2:
							cooc_matrix[(p1, p2)] += 1
			G = nx.Graph()
			for (p1, p2), count in cooc_matrix.items():
				if count >= 2: # An edge exists between two phrases if they appear together in the same text at least twice
					G.add_edge(p1, p2, weight=count)
			for phrase in top_phrases:
				if phrase not in G:
					G.add_node(phrase)
			plt.figure(figsize=(12, 8))
			pos = nx.spring_layout(G, k=0.5, iterations=50)  # Adjusted k for better spacing
			print(f"Position:\n{pos}")
			edge_weights = [G[u][v]['weight'] for u, v in G.edges()]
			print(f"Edge weights:\n{edge_weights}")
			nx.draw_networkx_edges(
				G=G, 
				pos=pos,
				width=[w * 0.1 for w in edge_weights],
				alpha=0.65,
				edge_color='#303030b7'
			)
			nx.draw_networkx_nodes(
				G, 
				pos,
				node_size=100,
				node_color='#1070b1',
				alpha=0.9,
			)
			nx.draw_networkx_labels(
				G, 
				pos,
				font_size=5,
				alpha=0.95,
				verticalalignment='baseline',
				horizontalalignment='left'
			)
			plt.title(f'Phrase Co-Occurrence Network for Topic {label} [before merging] ({len(G.nodes())} nodes, {len(G.edges())} edges)')
			plt.axis('off')
			plt.savefig(os.path.join(dataset_dir, f'cooccurrence_network_topic_{label}_before_merging.png'), bbox_inches='tight', dpi=300)
			plt.close()

	# Visualization 5: Top-K Phrases Bar Plot for Each Topic [before merging]
	if enable_visualizations:
		for label, topic_phrases in enumerate(topics_before_merging):
			if not topic_phrases:
				# print(f"Skipping Topic {label}: No phrases available.")
				continue
			counter = cluster_phrases[label]
			# print(f"Topic {label}: {len(counter)} phrases, Selecting Top-{len(topic_phrases)}")
			phrase_freq = {phrase: counter[phrase] for phrase in topic_phrases if phrase in counter}
			top_k_phrases_per_topic_before_merging = sorted(phrase_freq.items(), key=lambda x: x[1], reverse=True)[:10]
			if not top_k_phrases_per_topic_before_merging:
				continue
			phrases, frequencies = zip(*top_k_phrases_per_topic_before_merging)
			plt.figure(figsize=(14, 6))
			sns.barplot(x=frequencies, y=phrases, palette='Blues_r')
			plt.title(f'Top {len(top_k_phrases_per_topic_before_merging)} Phrases {len(phrase_freq)} in Topic {label} [before merging]')
			plt.xlabel('Frequency')
			plt.ylabel('Phrase')
			plt.savefig(os.path.join(dataset_dir, f'topK_phrases_topic_{label}_before_merging.png'), bbox_inches='tight')
			plt.close()

	# Visualization 6: Topic Similarity Heatmap (before merging)
	if enable_visualizations:
		plt.figure(figsize=(17, 12))
		sns.heatmap(
			data=similarity_matrix, 
			# annot=True, 
			cmap='YlOrRd', 
			vmin=0, 
			vmax=1, 
			square=True,
		)
		plt.title(f'Topic Similarity Matrix (Cosine Similarity) [before merging]')
		plt.xlabel('Topic ID')
		plt.ylabel('Topic ID')
		plt.savefig(os.path.join(dataset_dir, f'topic_similarity_heatmap_before_merging.png'), bbox_inches='tight')
		plt.close()
	
	# Visualization 7: Dendrogram of Topic Similarities (before merging)
	if enable_visualizations:
		sim_values = similarity_matrix[np.triu_indices(len(topics_before_merging), k=1)]
		if sim_values.size > 0:
			mean_sim = np.mean(sim_values)
			min_sim = np.min(sim_values)
			max_sim = np.max(sim_values)
			print(f"Similarity matrix stats: Mean={mean_sim:.3f}, Min={min_sim:.3f}, Max={max_sim:.3f}")
			merge_threshold = np.percentile(sim_values, 75) + 0.10
			print(f"Dynamic merge threshold (75th percentile): {merge_threshold:.4f}")
			# Convert similarity → distance
			dist_matrix = 1.0 - similarity_matrix
			dist_matrix = np.clip(dist_matrix, 0, 2)  # Ensure all distances are in [0, 2]
			# Zero out diagonal to make it a valid distance matrix
			np.fill_diagonal(dist_matrix, 0.0)
			from scipy.spatial.distance import squareform
			condensed_dist = squareform(dist_matrix)  # Converts to condensed form for linkage
			from scipy.cluster.hierarchy import linkage, dendrogram
			plt.figure(figsize=(17, 10))
			linkage_matrix = linkage(condensed_dist, method='average')
			dendrogram(
				linkage_matrix,
				labels=[f'Topic {i}' for i in range(len(topics_before_merging))],
				color_threshold=1 - merge_threshold
			)
			plt.title('Dendrogram of Topic Similarities [before merging]')
			plt.xlabel('Topics')
			plt.ylabel('Distance (1 - Cosine Similarity)')
			plt.axhline(y=1 - merge_threshold, color='red', linestyle='--', label=f'Merge Threshold ({merge_threshold:.4f})')
			plt.legend()
			plt.xticks(rotation=90, fontsize=8)
			plt.savefig(os.path.join(dataset_dir, f'similarity_dendrogram_before_merging_thresh_{merge_threshold:.4f}.png'), bbox_inches='tight')
			plt.close()
		else:
			print("Similarity matrix is empty.")

	# # Visualization 8: UMAP with Top Phrases
	# if enable_visualizations:
	# 	# Verify outliers definition (HDBSCAN noise points)
	# 	outliers = labels == -1  # Noise points from HDBSCAN
	# 	print(f"Noise points (outliers) in UMAP plot: {np.sum(outliers)}/{len(texts)} texts [{np.sum(outliers) / len(texts) * 100:.2f}%]")
		
	# 	# Get unique clusters (excluding noise)
	# 	unique_clusters = np.unique(labels[~outliers])
	# 	print(f">> {len(unique_clusters)} Unique Clusters (excluding noise) [{np.sum(outliers) / len(texts) * 100:.2f}% noise]")
	# 	if len(unique_clusters) > 0:
	# 		# Calculate centroids in 2D UMAP space
	# 		centroids = np.zeros((n_clusters, 2))
	# 		for i in range(n_clusters):
	# 			cluster_points = emb_umap[labels == i]
	# 			if len(cluster_points) > 0:
	# 				centroids[i] = np.mean(cluster_points, axis=0)
	# 		print(f"Centroids shape: {centroids.shape}")
			
	# 		# Assign outliers to nearest cluster based on distance
	# 		outlier_assignments = np.full(emb_umap.shape[0], -1)
	# 		if np.sum(outliers) > 0:
	# 			# Compute distances from outlier points to centroids
	# 			outlier_indices = np.where(outliers)[0]
	# 			outlier_points = emb_umap[outlier_indices]
	# 			distances = np.linalg.norm(outlier_points[:, np.newaxis] - centroids, axis=2)
	# 			# Assign each outlier to the nearest cluster
	# 			nearest_clusters = unique_clusters[np.argmin(distances, axis=1)]
	# 			outlier_assignments[outlier_indices] = nearest_clusters
			
	# 		plt.figure(figsize=(18, 10))
	# 		# Map cluster labels to colors from the 'tab20' palette
	# 		tab20_cmap = plt.cm.get_cmap('tab20')
	# 		cluster_colors = tab20_cmap(np.linspace(0, 1, len(unique_clusters)))
	# 		# Create a mapping of cluster labels to colors
	# 		cluster_color_map = {cluster: color for cluster, color in zip(unique_clusters, cluster_colors)}
			
	# 		# Plot inliers as empty circles with edge colors matching their cluster
	# 		for cluster in unique_clusters:
	# 			cluster_mask = labels == cluster
	# 			plt.scatter(
	# 				emb_umap[cluster_mask, 0],
	# 				emb_umap[cluster_mask, 1],
	# 				facecolors='none',
	# 				edgecolors=cluster_color_map[cluster],
	# 				marker='o',
	# 				s=30,
	# 				linewidths=1.1,
	# 				alpha=0.98,
	# 				label=None,
	# 				zorder=2,
	# 			)
			
	# 		# Plot outliers with same color as nearest cluster, less transparency
	# 		if np.sum(outliers) > 0:
	# 			plt.scatter(
	# 				emb_umap[outliers, 0],
	# 				emb_umap[outliers, 1],
	# 				# facecolors='none',
	# 				facecolors=[cluster_color_map[cluster] for cluster in outlier_assignments[outliers]],
	# 				marker='^',
	# 				s=15,
	# 				linewidths=1.0,
	# 				alpha=0.7,
	# 				label=None,
	# 				zorder=1,
	# 			)
	# 		# Plot centroids with colors matching their clusters
	# 		for i, cluster in enumerate(unique_clusters):
	# 			plt.scatter(
	# 				centroids[cluster, 0],
	# 				centroids[cluster, 1],
	# 				c=[cluster_color_map[cluster]],
	# 				marker='x',
	# 				s=300,
	# 				linewidths=3.5,
	# 				alpha=0.75,
	# 				zorder=3,
	# 			)
			
	# 		plt.title(f'2D UMAP Visualization of Text Embeddings with Top Phrases for {len(unique_clusters)} Clusters')
	# 		plt.xlabel('UMAP 1')
	# 		plt.ylabel('UMAP 2')
	# 		ax = plt.gca()
	# 		if ax.legend_ is not None:
	# 			ax.legend_.remove()
	# 		plt.savefig(os.path.join(dataset_dir, 'umap_cluster_visualization_with_phrases.png'), bbox_inches='tight')
	# 		plt.close()
	# 	else:
	# 		print("No unique clusters found, skipping UMAP visualization with top phrases...")

	# Visualization 9: Cluster Size vs. Term Count Plot
	if enable_visualizations:
		print("Cluster Size vs. Term Count Plot")
		print(f"Cluster Text Counts(before merging) {len(cluster_text_counts)}: {cluster_text_counts}")
		print(f"Term Counts per Cluster(before merging): {len(term_counts_per_cluster)}: {term_counts_per_cluster}")
		# Align clusters with valid phrases
		valid_clusters = [i for i in range(n_clusters) if i in cluster_text_counts and i < len(term_counts_per_cluster)]
		if valid_clusters:
			plt.figure(figsize=(19, 13))
			sns.scatterplot(
				x=[cluster_text_counts[i] for i in valid_clusters],
				y=[term_counts_per_cluster[i] for i in valid_clusters],
				hue=[i for i in valid_clusters],
				palette='tab20',
				size=[term_counts_per_cluster[i] for i in valid_clusters],
				sizes=(50, 500),
				legend=False,
			)
			for i in valid_clusters:
				plt.text(
					cluster_text_counts[i], 
					term_counts_per_cluster[i] + 5,
					f'Topic {i}',
					ha='center', 
					va='bottom',
					fontsize=10,
				)
			plt.title('Cluster Size vs. Number of Unique Terms')
			plt.xlabel('Number of Documents in Cluster')
			plt.ylabel('Number of Unique Terms')
			ax = plt.gca()
			if ax.legend_ is not None:
				ax.legend_.remove()
			# plt.legend(title='Cluster', bbox_to_anchor=(1.01, 1), loc='upper left')
			plt.savefig(os.path.join(dataset_dir, 'cluster_size_vs_term_count.png'), bbox_inches='tight')
			plt.close()
		else:
			print("No valid clusters found, skipping Cluster Size vs. Term Count Plot...")

	# Visualization 10: Interactive Topic Similarity Network
	if enable_visualizations:
		G = nx.Graph()
		for i in range(len(topics_before_merging)):
				G.add_node(i, label=f'Topic {i}')
		edge_weights = []
		for i in range(len(topics_before_merging)):
				for j in range(i + 1, len(topics_before_merging)):
						sim = similarity_matrix[i, j]
						if sim > 0.5:
								G.add_edge(i, j, weight=sim)
								edge_weights.append(sim)
		pos = nx.spring_layout(G)
		edge_x = []
		edge_y = []
		edge_text = []
		for edge in G.edges():
				x0, y0 = pos[edge[0]]
				x1, y1 = pos[edge[1]]
				edge_x.extend([x0, x1, None])
				edge_y.extend([y0, y1, None])
				weight = G[edge[0]][edge[1]]['weight']
				edge_text.extend([f'Similarity: {weight:.2f}', None, None])
		node_x = [pos[i][0] for i in G.nodes()]
		node_y = [pos[i][1] for i in G.nodes()]
		node_text = [f'Topic {i}' for i in G.nodes()]
		fig = go.Figure()
		fig.add_trace(go.Scatter(
				x=edge_x, y=edge_y,
				mode='lines',
				line=dict(width=2, color='gray'),
				hoverinfo='text',
				text=edge_text,
				showlegend=False
		))
		fig.add_trace(go.Scatter(
				x=node_x, y=node_y,
				mode='markers+text',
				text=node_text,
				textposition='top center',
				marker=dict(size=20, color='lightblue'),
				hoverinfo='text',
				name='Topics'
		))
		fig.update_layout(
				title='Interactive Topic Similarity Network (Edges for Similarity > 0.5)',
				showlegend=True,
				hovermode='closest',
				margin=dict(b=20, l=5, r=5, t=40),
				xaxis=dict(showgrid=False, zeroline=False),
				yaxis=dict(showgrid=False, zeroline=False)
		)
		fig.write_html(os.path.join(dataset_dir, 'topic_similarity_network_interactive.html'))

	# Merge similar topics
	print(f"\n>> Merging similar topics with dynamic merging threshold {merge_threshold:.4f}")
	merged_topics = []
	used_indices = set()
	min_topics = max(1, len(topics_before_merging) // 2)
	max_merges = len(topics_before_merging) - min_topics
	merge_count = 0
	for i in range(len(topics_before_merging)):
		if i in used_indices:
			continue
		merged_words = set(topics_before_merging[i])
		merged_indices = {i}
		used_indices.add(i)
		for j in range(len(topics_before_merging)):
			if j in used_indices or i == j or merge_count >= max_merges:
				continue
			if similarity_matrix[i, j] > merge_threshold:
				merged_words.update(topics_before_merging[j])
				merged_indices.add(j)
				used_indices.add(j)
				merge_count += 1
		
		# Aggregate frequencies and prioritize diversity
		counter = Counter()
		for topic_idx in merged_indices:
			for phrase in topics_before_merging[topic_idx]:
				for orig_counter in cluster_phrases.values():
					if phrase in orig_counter:
						counter[phrase] += orig_counter[phrase]
		
		# Score phrases with diversity bonus
		phrase_scores = []
		seen_words = set()
		for phrase, count in counter.items():
			words = set(phrase.split())
			diversity_bonus = sum(1 for word in words if word not in seen_words)
			score = count * (1 + 0.2 * diversity_bonus)
			phrase_scores.append((phrase, count, score))
			seen_words.update(words)
		phrase_scores.sort(key=lambda x: x[2], reverse=True)
		print(f"Topic {i} contains {len(counter)} phrases before merging")
		sorted_phrases = [
			phrase 
			for phrase, _, _ in phrase_scores[:top_k_words]
		]
		print(f"\tTopic {i} contains {len(sorted_phrases)} phrases after merging")
		if sorted_phrases:
			merged_topics.append(sorted_phrases)
	print(f"Topics Reduced from {len(topics_before_merging)} to {len(merged_topics)} topics after merging with meriging threshold {merge_threshold}")

	# Visualization 11: Topic Diversity Plot (after merging)
	if enable_visualizations:
		unique_terms_per_topic = [len(set(topic)) for topic in merged_topics]
		plt.figure(figsize=(17, 7))
		plt.bar(range(len(merged_topics)), unique_terms_per_topic, color='#3785e6')
		plt.title('Number of Unique Terms per Topic (after merging)')
		plt.xlabel('Topic ID')
		plt.ylabel('Number of Unique Terms')
		plt.xticks(range(len(merged_topics)))
		plt.savefig(os.path.join(dataset_dir, 'merged_topic_diversity.png'), bbox_inches='tight')
		plt.close()

		# Compute topic diversity (Jaccard similarity between topics)
		topic_sets = [set(topic) for topic in merged_topics]
		jaccard_matrix = np.zeros((len(merged_topics), len(merged_topics)))
		for i in range(len(merged_topics)):
			for j in range(i + 1, len(merged_topics)):
				intersection = len(topic_sets[i] & topic_sets[j])
				union = len(topic_sets[i] | topic_sets[j])
				jaccard_matrix[i, j] = intersection / union if union > 0 else 0
				jaccard_matrix[j, i] = jaccard_matrix[i, j]
		plt.figure(figsize=(15, 11))
		sns.heatmap(
			data=jaccard_matrix, 
			# annot=True, 
			cmap='YlGnBu', 
			vmin=0, 
			vmax=1, 
			square=True,
		)
		plt.title(f'Merged Topic Diversity (Jaccard Similarity Between Topics) meriging threshold {merge_threshold}')
		plt.xlabel('Topic ID')
		plt.ylabel('Topic ID')
		plt.savefig(os.path.join(dataset_dir, 'merged_topic_diversity_jaccard_similarity.png'), bbox_inches='tight')
		plt.close()

	# Visualization 12: Topic Distribution Comparison: Before vs. After Merging
	if enable_visualizations:
		plt.figure(figsize=(19, 10))
		bars_before = plt.bar(
			[i - 0.1 for i in range(n_clusters)],
			[cluster_text_counts[i] for i in range(n_clusters) if i in cluster_text_counts],
			width=0.2,
			color='#3785e6',
			label=f'Before Merging: {sum(cluster_text_counts[i] for i in range(n_clusters))} in {n_clusters} clusters'
		)
		bars_after = plt.bar(
			[i + 0.1 for i in range(len(merged_topics))],
			[len(topic) for topic in merged_topics],
			width=0.2,
			color='#e45151',
			label=f'After Merging (Terms): {sum(len(topic) for topic in merged_topics)} in {len(merged_topics)} clusters'
		)
		plt.title('Cluster Distribution: Before vs. After Merging')
		plt.xlabel('Cluster/Topic')
		plt.xticks(range(max(n_clusters, len(merged_topics))), labels=range(max(n_clusters, len(merged_topics))), fontsize=10, va='center', ha='center', rotation=90)
		plt.ylabel('Count')
		plt.legend()
		plt.savefig(os.path.join(dataset_dir, f'topic_distribution_original_vs_merged_thresh_{merge_threshold:.4f}.png'), bbox_inches='tight')
		plt.close()
	
	# Visualization 13: Noise Analysis Plot
	if enable_visualizations:
		noise_texts = [texts[i] for i, label in enumerate(labels) if label == -1]
		noise_lengths = [len(text.split()) for text in noise_texts]
		noise_stopword_ratios = [sum(1 for word in text.split() if word in CUSTOM_STOPWORDS) / max(1, len(text.split())) for text in noise_texts]
		
		plt.figure(figsize=(18, 10))
		plt.subplot(1, 2, 1)
		plt.hist(noise_lengths, bins=50, color='salmon', edgecolor='black')
		plt.title('Text Length Distribution of Noise Points')
		plt.xlabel('Text Length (Words)')
		plt.ylabel('Number of Texts')
		plt.subplot(1, 2, 2)
		plt.hist(noise_stopword_ratios, bins=50, color='lightgreen', edgecolor='black')
		plt.title('Stopword Ratio Distribution of Noise Points')
		plt.xlabel('Stopword Ratio')
		plt.ylabel('Number of Texts')
		plt.tight_layout()
		plt.savefig(os.path.join(dataset_dir, 'noise_analysis.png'), bbox_inches='tight')
		plt.close()

	# Visualization 14: Phrase Co-Occurrence Network for Each Topic [after merging]
	if enable_visualizations:
		print(f"Generating co-occurrence networks for {len(merged_topics)} topics [after merging]...")
		# Map merged topic indices to original cluster indices
		cluster_to_merged = {}
		current_merged_idx = 0
		used_indices = set()
		for i in range(len(topics_before_merging)):
			if i in used_indices:
				continue
			merged_indices = {i}
			used_indices.add(i)
			for j in range(len(topics_before_merging)):
				if j in used_indices or i == j:
					continue
				if similarity_matrix[i, j] > merge_threshold:
					merged_indices.add(j)
					used_indices.add(j)
			for orig_idx in merged_indices:
				cluster_to_merged[orig_idx] = current_merged_idx
			current_merged_idx += 1
		for merged_idx, topic_phrases in enumerate(merged_topics):
			if not topic_phrases:
					# print(f"Skipping Merged Topic {merged_idx}: No phrases available.")
					continue
			# Select top 10 phrases by frequency to reduce clutter
			counter = Counter()
			original_clusters = [orig_idx for orig_idx, m_idx in cluster_to_merged.items() if m_idx == merged_idx]
			for orig_idx in original_clusters:
					for phrase in cluster_phrases[orig_idx]:
							counter[phrase] += cluster_phrases[orig_idx][phrase]
			phrase_freq = {phrase: counter[phrase] for phrase in topic_phrases if phrase in counter}
			top_phrases = sorted(phrase_freq.items(), key=lambda x: x[1], reverse=True)[:10]
			top_phrases = [phrase for phrase, _ in top_phrases]
			if not top_phrases:
					# print(f"Skipping Merged Topic {merged_idx}: No phrases after filtering.")
					continue
			# Collect texts from all original clusters that were merged into this topic
			cluster_texts = [
					texts[i] for i, l in enumerate(labels)
					if l in original_clusters and is_english(texts[i], ft_model)
			]
			if not cluster_texts:
					print(f"Skipping Merged Topic {merged_idx}: No valid texts for co-occurrence.")
					continue
			phrase_set = set(top_phrases)
			cooc_matrix = defaultdict(int)
			for text in cluster_texts:
				phrases = kw_model.extract_keywords(
					text,
					keyphrase_ngram_range=(1, 3),
					stop_words="english",
					top_n=15 if len(text.split()) > 100 else 5,
					diversity=0.7,
				)
				valid_phrases = []
				seen_phrases = set()
				for phrase, _ in phrases:
					words = phrase.split()
					stopword_count = sum(1 for w in words if w in CUSTOM_STOPWORDS)
					if stopword_count / len(words) > 0.6 or len(words) < 2:
						continue
					normalized = " ".join(word for i, word in enumerate(words) if i == 0 or word != words[i-1])
					if len(normalized.split()) >= 2 and normalized not in seen_phrases:
						valid_phrases.append(normalized)
						seen_phrases.add(normalized)
				text_phrases = set(valid_phrases).intersection(phrase_set)
				for p1 in text_phrases:
					for p2 in text_phrases:
						if p1 < p2:
							cooc_matrix[(p1, p2)] += 1
			G = nx.Graph()
			for (p1, p2), count in cooc_matrix.items():
				if count >= 2: # An edge exists between two phrases if they appear together in the same text at least twice
					G.add_edge(p1, p2, weight=count)
			for phrase in top_phrases:
				if phrase not in G:
					G.add_node(phrase)
			plt.figure(figsize=(12, 8))
			pos = nx.spring_layout(G, k=0.5, iterations=50)  # Adjusted k for better spacing
			edge_weights = [G[u][v]['weight'] for u, v in G.edges()]
			nx.draw_networkx_edges(
				G=G, 
				pos=pos,
				width=[w * 0.1 for w in edge_weights],  # Scale edge width
				alpha=0.6,
				edge_color='#474646'
			)
			nx.draw_networkx_nodes(
				G=G, 
				pos=pos,
				node_size=150,
				node_color='#df9100',
				alpha=0.9
			)
			nx.draw_networkx_labels(
				G=G, 
				pos=pos,
				font_size=5,
				alpha=0.95,
				verticalalignment='center',
				horizontalalignment='center'
			)
			plt.title(f'Phrase Co-Occurrence Network for Merged Topic {merged_idx} ({len(G.nodes())} nodes, {len(G.edges())} edges)')
			plt.axis('off')
			plt.savefig(os.path.join(dataset_dir, f'cooccurrence_network_merged_topic_{merged_idx}.png'), bbox_inches='tight', dpi=300)
			plt.close()

	flat_topics = set(word for topic in merged_topics for word in topic)
	print(f"Extracted {len(flat_topics)} unique topic terms after merging")
	return merged_topics, flat_topics


def get_visual_based_annotation_old(
		csv_file: str,
		vlm_model_name: str,
		batch_size: int,
		device: str,
		num_workers: int,
		verbose: bool,
		metadata_fpth: str,
		topk: int = 3,
	):
	if verbose:
		print(f"Semi-Supervised label extraction from image data (using VLM) batch_size: {batch_size}".center(160, "-"))
	
	visual_based_annotation_start_time = time.time()
	
	# Load categories
	CATEGORIES_FILE = "categories.json"
	object_categories, scene_categories, activity_categories = load_categories(file_path=CATEGORIES_FILE)
	candidate_labels = list(set(object_categories + scene_categories + activity_categories))
	texts = [f"This is a photo of {lbl}." for lbl in candidate_labels]
	
	gpu_name = torch.cuda.get_device_name(device)
	total_gpu_memory = torch.cuda.get_device_properties(0).total_memory / 1024**3 # GB
	available_gpu_memory = torch.cuda.mem_get_info()[0] / 1024**3 # GB
	print(f"Total GPU memory: {total_gpu_memory:.2f} GB ({gpu_name})")
	print(f"Available GPU memory: {available_gpu_memory:.2f} GB ({gpu_name})")

	# Setup model
	model = AutoModel.from_pretrained(
		pretrained_model_name_or_path=vlm_model_name,
		torch_dtype=torch.float16 if available_gpu_memory < 7 else torch.float32,
		device_map=device,
	).eval()
	if available_gpu_memory > 7:
		model = torch.compile(model, mode="reduce-overhead")
	print(model.parameters().__next__().dtype)
	processor = AutoProcessor.from_pretrained(pretrained_model_name_or_path=vlm_model_name)
	
	text_inputs = processor(
		text=texts,
		padding="max_length",
		max_length=64,
		return_tensors="pt",
	).to(device)
	
	with torch.amp.autocast(device_type=device.type, enabled=torch.cuda.is_available()):
		text_embeddings = model.get_text_features(**text_inputs)
		text_embeddings = text_embeddings / text_embeddings.norm(dim=-1, keepdim=True)
	
	# Load dataframe
	dtypes = {
		'doc_id': str, 'id': str, 'label': str, 'title': str,
		'description': str, 'img_url': str, 'enriched_document_description': str,
		'raw_doc_date': str, 'doc_year': float, 'doc_url': str,
		'img_path': str, 'doc_date': str, 'dataset': str, 'date': str,
	}
	if verbose:
		print(f"Loading metadata from {csv_file}...")
	df = pd.read_csv(csv_file, on_bad_lines='skip', dtype=dtypes, low_memory=False)
	if verbose:
		print(f"FULL Dataset {type(df)} {df.shape}\n{list(df.columns)}")

	img_paths = df['img_path'].tolist()

	combined_labels = [[] for _ in range(len(img_paths))]

	img_path_batches = [img_paths[i:i+batch_size] for i in range(0, len(img_paths), batch_size)]

	for batch_idx, batch in enumerate(tqdm(img_path_batches, desc="Processing batched images")):
		batch_start_idx = batch_idx * batch_size
		
		images = []
		valid_global_indices = []
		
		# Load images with proper index tracking
		for local_i, pth in enumerate(batch):
			global_idx = batch_start_idx + local_i
			
			try:
				if os.path.exists(pth):
					image = Image.open(pth).convert("RGB")
					images.append(image)
					valid_global_indices.append(global_idx)
				else:
					combined_labels[global_idx] = []
			except Exception as e:
				print(f"ERROR: failed to load image from {pth} => {e}")
				combined_labels[global_idx] = []
		
		# Skip if no valid images in batch
		if not images:
			continue
		
		try:
			# Process batch
			image_inputs = processor(
				images=images,
				padding="max_length",
				max_num_patches=4096,
				return_tensors="pt",
			).to(device)
			
			with torch.amp.autocast(device_type=device.type, enabled=torch.cuda.is_available()):
				image_embeddings = model.get_image_features(**image_inputs)
				image_embeddings = image_embeddings / image_embeddings.norm(dim=-1, keepdim=True)
				similarities = image_embeddings @ text_embeddings.T
			
			for processed_idx, global_idx in enumerate(valid_global_indices):
				topk_probs, topk_indices = similarities[processed_idx].topk(topk)
				topk_labels = [candidate_labels[idx] for idx in topk_indices]
				combined_labels[global_idx] = topk_labels
			
			del image_inputs, image_embeddings, similarities
		except Exception as e:
			print(f"ERROR: failed to process batch {batch_start_idx}-{batch_start_idx + len(batch)}: {e}")
			# Assign empty results for failed batch
			for global_idx in valid_global_indices:
				if not combined_labels[global_idx]:  # Only if not already assigned
					combined_labels[global_idx] = []
		
		# Memory cleanup every few batches
		if batch_idx % 10 == 0:
			torch.cuda.empty_cache()

	df['visual_based_labels'] = combined_labels
	df.to_csv(metadata_fpth, index=False)
	print(f"Processed {len(img_paths)} images, generated {sum(1 for labels in combined_labels if labels)} valid results")
	print(f"Visual-based annotation Elapsed time: {time.time() - visual_based_annotation_start_time:.2f} sec".center(160, " "))
	return combined_labels


	# Visualization 0: Raw Embeddings into 2D for better debugging
	print(f"Reducing embeddings: {embeddings.shape} to 2D for visualization using UMAP")
	umap_reducer = umap.UMAP(
		n_neighbors=15,
		min_dist=0.1,
		densmap=True,
		spread=1.0,
		n_components=2, 
		random_state=42, 
		metric='cosine',
	)
	emb_umap = umap_reducer.fit_transform(embeddings)
	if enable_visualizations:
		# Visualize embeddings with UMAP
		print(f"Reducing embeddings: {embeddings.shape} to 2D for visualization using UMAP")
		plt.figure(figsize=(18, 10))
		plt.scatter(emb_umap[:, 0], emb_umap[:, 1], s=25, c='#f1f8ff', edgecolors='#0078e9', alpha=0.8)
		plt.title(f"UMAP Visualization of Embeddings ({dataset_size} Texts)")
		plt.xlabel("UMAP Dimension 1")
		plt.ylabel("UMAP Dimension 2")
		plt.savefig(os.path.join(dataset_dir, f'umap_raw_embeddings_{embeddings.shape[0]}_x_{embeddings.shape[1]}.png'), bbox_inches='tight')
		print(f"UMAP visualization saved to {os.path.join(dataset_dir, f'umap_raw_embeddings_{embeddings.shape[0]}_x_{embeddings.shape[1]}.png')}")


############################################################################################################################
def evaluate_retrieval_performance(
		model: torch.nn.Module,
		validation_loader: DataLoader,
		device: str,
		topK_values: List[int],
	):
	start_time = time.time()
	dataset_name = validation_loader.name
	model_name = model.__class__.__name__
	model_arch = model.name
	print(f">> Evaluating {model_name} {model_arch} Retrieval Performance [{dataset_name}]: {topK_values}...")
	model.eval()  # dropout is disabled, ensuring deterministic outputs
	image_embeddings = []
	image_labels = []

	try:
		class_names = validation_loader.dataset.dataset.classes
	except:
		class_names = validation_loader.dataset.unique_labels
	
	n_classes = len(class_names)
	torch.cuda.empty_cache() # Clear GPU memory cache

	with torch.no_grad():
		text_inputs = clip.tokenize(texts=class_names).to(device, non_blocking=True)
		with torch.amp.autocast(device_type=device.type, enabled=torch.cuda.is_available()):
			class_text_embeddings = model.encode_text(text_inputs)
		class_text_embeddings = class_text_embeddings / class_text_embeddings.norm(dim=-1, keepdim=True)
		for bidx, (images, _, class_indices) in enumerate(validation_loader):
			images = images.to(device, non_blocking=True)
			class_indices = class_indices.to(device, non_blocking=True)
			with torch.amp.autocast(device_type=device.type, enabled=torch.cuda.is_available()):
				image_embeds = model.encode_image(images)
			image_embeds = image_embeds / image_embeds.norm(dim=-1, keepdim=True)
			image_embeddings.append(image_embeds.cpu())
			image_labels.extend(class_indices.cpu())

	# Aggregate and normalize embeddings
	image_embeddings = torch.cat(image_embeddings, dim=0)
	image_labels = torch.tensor(image_labels)
	class_text_embeddings = class_text_embeddings.cpu()
	similarity_matrix = image_embeddings @ class_text_embeddings.T

	# print("Similarity matrix stats:")
	# print(
	# 		type(similarity_matrix),
	# 		similarity_matrix.shape,
	# 		similarity_matrix.dtype,
	# 		similarity_matrix.min(),
	# 		similarity_matrix.max(),
	# 		similarity_matrix.mean(),
	# 		similarity_matrix.std(),
	# )
	# print(similarity_matrix[:10, :10])  # ensure values are reasonable (e.g., -1 to 1).

	image_to_text_metrics = get_retrieval_metrics(
		similarity_matrix=similarity_matrix,
		query_labels=image_labels,
		candidate_labels=torch.arange(n_classes),
		topK_values=topK_values,
		mode="Image-to-Text",
		class_counts=None,  # No class counts for Image-to-Text
		max_k=n_classes,  # Pass max_k for Image-to-Text to limit K to the number of classes
	)

	text_to_image_metrics = get_retrieval_metrics(
		similarity_matrix=class_text_embeddings @ image_embeddings.T,
		query_labels=torch.arange(n_classes),
		candidate_labels=image_labels,
		topK_values=topK_values,
		mode="Text-to-Image",
		class_counts=torch.bincount(image_labels),  # Count number of occurrences of each value in array of non-negative ints.
		max_k=None,  # No limit on K for Text-to-Image
	)
	metrics = {
		"img2txt": image_to_text_metrics,
		"txt2img": text_to_image_metrics,
	} 
	print(f"Elapsed_t: {time.time()-start_time:.1f} sec".center(150, "-"))

	return metrics

def get_retrieval_metrics(
		similarity_matrix: torch.Tensor,
		query_labels: torch.Tensor,
		candidate_labels: torch.Tensor,
		topK_values: List[int],
		mode: str = "Image-to-Text",
		class_counts: torch.Tensor = None,
		max_k: int = None, # limit K values (None for no limit)
	):

	num_queries, num_candidates = similarity_matrix.shape
	assert num_queries == len(query_labels), "Number of queries must match labels"
	assert query_labels.device == candidate_labels.device, "query_labels and candidate_labels must be on the same device"
	num_classes = len(torch.unique(candidate_labels))

	if max_k is not None:
		valid_K_values = [K for K in topK_values if K <= max_k]
	else:
		valid_K_values = topK_values  # No limit on K values

	if len(valid_K_values) < len(topK_values):
		print(f"\t<!> Warning: K values: ({set(topK_values) - set(valid_K_values)}) exceed the number of classes ({num_classes}) => ignored!")

	metrics = {
		"mP": {},
		"mAP": {},
		"Recall": {},
	}

	for K in valid_K_values:
		top_k_indices = torch.argsort(-similarity_matrix, dim=1)[:, :K].cpu()
		precision, recall, ap = [], [], []
		for i in range(num_queries):
			true_label = query_labels[i]
			retrieved_labels = candidate_labels[top_k_indices[i]]
			correct = (retrieved_labels == true_label).sum().item()
			
			# 1. Precision @ K
			precision.append(correct / K)

			# 2. Compute Recall@K with division by zero protection
			if mode == "Image-to-Text":
				relevant_count = 1  # Single relevant item per query [single label per image]
			else:
				relevant_count = (
					class_counts[true_label].item()
					if class_counts is not None
					else 0
				)
			if relevant_count == 0:
				recall.append(0.0)
			else:
				recall.append(correct / relevant_count)
			
			# 3. Compute AP@K with proper normalization
			relevant_positions = torch.where(retrieved_labels == true_label)[0]
			p_at = []
			cumulative_correct = 0
			for pos in relevant_positions:
				if pos < K:  # Only consider positions within top-K
					cumulative_correct += 1
					precision_at_rank = cumulative_correct / (pos + 1)  # pos is 0-based
					p_at.append(precision_at_rank)
			# Determine normalization factor
			if mode == "Image-to-Text":
				R = 1 # Always 1 relevant item for image-to-text
			else:
				R = (
					class_counts[true_label].item()
					if class_counts is not None
					else 0
				)
			# Handle queries with no relevant items or no retrieved items
			if R == 0 or len(p_at) == 0:
				ap.append(0.0)
			else:
				ap.append(sum(p_at) / min(R, K))  # Normalize by min(R, K)
		# Store metrics for this K
		metrics["mP"][str(K)] = torch.tensor(precision).mean().item()
		metrics["mAP"][str(K)] = torch.tensor(ap).mean().item()
		metrics["Recall"][str(K)] = torch.tensor(recall).mean().item()
	return metrics

def get_in_batch_validation_metrics(
		model: torch.nn.Module,
		validation_loader: DataLoader,
		criterion: torch.nn.Module,
		device: str = "cuda",
		topK_values: List[int] = [1, 3, 5],
	):
	start_time = time.time()
	torch.cuda.empty_cache()

	free_mem = torch.cuda.mem_get_info()[0] / (1024 ** 3)
	available_mem = free_mem * 0.95  # Use 80% of available memory

	embed_dim = model.embed_dim if hasattr(model, 'embed_dim') else 512  # Standard CLIP embedding dimension
	print(f"{hasattr(model, 'embed_dim')} | embed_dim: {embed_dim}")
	mem_per_sample = embed_dim * 4 * 2 / (1024 ** 3)  # Memory needed per sample in GB
	max_samples_in_memory = int(available_mem / mem_per_sample)
	chunk_size = max(32, min(max_samples_in_memory, 1024))
	
	dataset_name = validation_loader.name
	model_name = model.__class__.__name__
	model_arch = model.name
	print(f">> Evaluating {model_name} {model_arch} [in-batch Loss & Accuracy] [{dataset_name}]: {topK_values}...")
	print(f"   Using memory-efficient chunking with chunk size: {chunk_size} (based on {free_mem:.2f}GB free GPU memory)")
	
	model.eval()
	total_loss = 0
	total_img2txt_correct = 0
	total_txt2img_correct = 0
	num_batches = len(validation_loader)
	total_samples = len(validation_loader.dataset)
	
	try:
		class_names = validation_loader.dataset.dataset.classes
	except:
		class_names = validation_loader.dataset.unique_labels
	
	num_classes = len(class_names)
	
	valid_img2txt_k_values = [K for K in topK_values if K <= num_classes]
	if len(valid_img2txt_k_values) < len(topK_values):
		print(f"\t<!> Warning: K values ({set(topK_values) - set(valid_img2txt_k_values)}) exceed the number of classes ({num_classes}) for Image-to-Text. => ignored.")
	
	valid_txt2img_k_values = topK_values
	img2txt_topk_accuracy = {k: 0 for k in valid_img2txt_k_values}
	txt2img_topk_accuracy = {k: 0 for k in valid_txt2img_k_values}
	cosine_similarities = []
	
	# Store all embeddings and labels for efficient processing
	all_image_embeddings = []
	all_text_embeddings = []
	all_labels = []
	
	# First pass: compute loss and collect embeddings
	with torch.no_grad():
		for bidx, (images, tokenized_labels, labels_indices) in enumerate(validation_loader):
				batch_size = images.size(0)
				
				# Process data in chunks to save memory
				for chunk_start in range(0, batch_size, chunk_size):
						chunk_end = min(chunk_start + chunk_size, batch_size)
						chunk_images = images[chunk_start:chunk_end].to(device, non_blocking=True)
						chunk_tokenized_labels = tokenized_labels[chunk_start:chunk_end].to(device, non_blocking=True)
						chunk_labels_indices = labels_indices[chunk_start:chunk_end].to(device, non_blocking=True)
						chunk_size_actual = chunk_images.size(0)
						
						# Forward pass to get logits
						with torch.amp.autocast(device_type=device.type, enabled=torch.cuda.is_available()):
							logits_per_image, logits_per_text = model(chunk_images, chunk_tokenized_labels)
							# Ground Truth
							ground_truth = torch.arange(start=0, end=chunk_size_actual, dtype=torch.long, device=device)
						
							# Validation Loss: Average of both losses
							loss_img = criterion(logits_per_image, ground_truth)
							loss_txt = criterion(logits_per_text, ground_truth)
							batch_loss = 0.5 * (loss_img.item() + loss_txt.item())
							total_loss += batch_loss * (chunk_size_actual / batch_size)  # Weight by portion of batch
						
						# Map in-batch indices to actual labels
						batch_labels = chunk_labels_indices  # [chunk_size], actual class indices
						
						# Top-1 Accuracy for Image-to-Text
						pred_lbl_per_img_idxs = torch.argmax(logits_per_image, dim=1)  # [chunk_size]
						img2txt_correct = 0
						for i in range(chunk_size_actual):
								pred_idx = pred_lbl_per_img_idxs[i].item()
								true_label = batch_labels[i].item()
								pred_label = batch_labels[pred_idx].item()
								if pred_label == true_label:
										img2txt_correct += 1
						total_img2txt_correct += img2txt_correct
						
						# Top-1 Accuracy for Text-to-Image
						pred_img_per_lbl_idxs = torch.argmax(logits_per_text, dim=1)  # [chunk_size]
						txt2img_correct = 0
						for i in range(chunk_size_actual):
								pred_idx = pred_img_per_lbl_idxs[i].item()
								true_label = batch_labels[i].item()
								pred_label = batch_labels[pred_idx].item()
								if pred_label == true_label:
										txt2img_correct += 1
						total_txt2img_correct += txt2img_correct
						
						# Top-K Accuracy for Image-to-Text
						for k in valid_img2txt_k_values:
								effective_k = min(k, chunk_size_actual)
								topk_predicted_labels_values, topk_predicted_labels_idxs = torch.topk(logits_per_image, k=effective_k, dim=1)
								correct = 0
								for i in range(chunk_size_actual):
										topk_indices = topk_predicted_labels_idxs[i]  # [k]
										true_label = batch_labels[i].item()
										for idx in topk_indices:
												pred_label = batch_labels[idx].item()
												if pred_label == true_label:
														correct += 1
														break
								img2txt_topk_accuracy[k] += correct
						
						# Top-K Accuracy for Text-to-Image
						for k in valid_txt2img_k_values:
								effective_k = min(k, chunk_size_actual)
								topk_predicted_images_values, topk_predicted_images_idxs = torch.topk(logits_per_text, k=effective_k, dim=1)
								correct = 0
								for i in range(chunk_size_actual):
										topk_indices = topk_predicted_images_idxs[i]  # [k]
										true_label = batch_labels[i].item()
										for idx in topk_indices:
												pred_label = batch_labels[idx].item()
												if pred_label == true_label:
														correct += 1
														break
								txt2img_topk_accuracy[k] += correct
						
						# Compute and store embeddings efficiently
						with torch.no_grad():
								# Compute embeddings:
								with torch.amp.autocast(device_type=device.type, enabled=torch.cuda.is_available()):
									image_embeddings = model.encode_image(chunk_images)
									text_embeddings = model.encode_text(chunk_tokenized_labels)
								
								image_embeddings = F.normalize(image_embeddings, dim=-1)									
								text_embeddings = F.normalize(text_embeddings, dim=-1)
								all_image_embeddings.append(image_embeddings.cpu())
								all_text_embeddings.append(text_embeddings.cpu())
								all_labels.extend(chunk_labels_indices.cpu().tolist()) # [chunk_size] store actual class indices
								
								# Compute cosine similarity
								cos_sim = F.cosine_similarity(image_embeddings, text_embeddings, dim=-1).cpu().numpy()
								cosine_similarities.extend(cos_sim)
						
						# Clean up GPU memory
						del chunk_images, chunk_tokenized_labels, chunk_labels_indices
						del logits_per_image, logits_per_text, image_embeddings, text_embeddings
						torch.cuda.empty_cache()
				
				# if (bidx + 1) % 10 == 0 or bidx == num_batches - 1:
				# 		print(f"  Processed {bidx+1}/{num_batches} batches")
	
	# Compute average metrics
	avg_val_loss = total_loss / num_batches
	img2txt_acc = total_img2txt_correct / total_samples
	txt2img_acc = total_txt2img_correct / total_samples
	img2txt_topk_accuracy = {k: v / total_samples for k, v in img2txt_topk_accuracy.items()}
	txt2img_topk_accuracy = {k: v / total_samples for k, v in txt2img_topk_accuracy.items()}
	cosine_sim_mean = np.mean(cosine_similarities) if cosine_similarities else 0.0
	
	metrics = {
		"val_loss": float(avg_val_loss),
		"img2txt_acc": float(img2txt_acc),
		"txt2img_acc": float(txt2img_acc),
		"img2txt_topk_acc": {str(k): float(v) for k, v in img2txt_topk_accuracy.items()},
		"txt2img_topk_acc": {str(k): float(v) for k, v in txt2img_topk_accuracy.items()},
		"cosine_similarity": float(cosine_sim_mean),
	}
	print(f"Elapsed_t: {time.time()-start_time:.1f} sec (total samples: {total_samples})".center(150, "-"))
	return metrics

def get_full_set_validation_metrics(
		model: torch.nn.Module,
		validation_loader: DataLoader,
		criterion: torch.nn.Module,
		device: str,
		print_every: int,
		topK_values: List[int],
	) -> Dict[str, float]:
	start_time = time.time()
	dataset_name = validation_loader.name
	model_name = model.__class__.__name__
	model_arch = model.name
	
	try:
		class_names = validation_loader.dataset.dataset.classes
	except:
		class_names = validation_loader.dataset.unique_labels
	n_classes = len(class_names)
	i2t_valid_k_values = [k for k in topK_values if k <= n_classes]

	if len(i2t_valid_k_values) < len(topK_values):
		print(f"Warning: K values {set(topK_values) - set(i2t_valid_k_values)} exceed the number of classes ({n_classes}) for image-to-text retrieval")
	print(f">> Evaluating {model_name} {model_arch} [Full Loss & Accuracy] [{dataset_name}]...")
	print(f"   Image-to-Text topK: {i2t_valid_k_values}, Text-to-Image topK: {topK_values}")
	torch.cuda.empty_cache()

	free_mem = torch.cuda.mem_get_info()[0] / (1024 ** 3)
	available_mem = free_mem * 0.8
	embed_dim = 512
	mem_per_sample = embed_dim * 4 * 2 / (1024 ** 3)
	max_samples_in_memory = int(available_mem / mem_per_sample)
	chunk_size = max(32, min(max_samples_in_memory, 1024))
	max_img_chunk = max(32, min(max_samples_in_memory, 4096))
	print(f"Dynamic chunk size: [{chunk_size}/max:{max_img_chunk}] (based on {free_mem:.2f}GB free GPU memory)")

	model.eval()
	total_loss = 0
	num_batches = len(validation_loader)
	total_samples = len(validation_loader.dataset)
	all_image_embeds = []
	all_text_embeds = []
	cosine_similarities = []
	img2txt_mrr = []

	with torch.no_grad():
		text_inputs = clip.tokenize(class_names).to(device, non_blocking=True)
		class_text_embeddings = model.encode_text(text_inputs)
		class_text_embeddings = F.normalize(class_text_embeddings, dim=-1)
		for bidx, (images, tokenized_labels, labels_indices) in enumerate(validation_loader):
			images = images.to(device, non_blocking=True)
			tokenized_labels = tokenized_labels.to(device, non_blocking=True)
			batch_size = images.size(0)
			logits_per_image, logits_per_text = model(images, tokenized_labels)
			image_embeds = model.encode_image(images)
			text_embeds = model.encode_text(tokenized_labels)
			image_embeds = F.normalize(image_embeds, dim=-1)
			text_embeds = F.normalize(text_embeds, dim=-1)
			ground_truth = torch.arange(batch_size, dtype=torch.long, device=device)
			loss_img = criterion(logits_per_image, ground_truth)
			loss_txt = criterion(logits_per_text, ground_truth)
			batch_loss = 0.5 * (loss_img.item() + loss_txt.item())
			total_loss += batch_loss
			all_image_embeds.append(image_embeds.cpu())
			all_text_embeds.append(text_embeds.cpu())
			cos_sim = F.cosine_similarity(image_embeds, text_embeds, dim=-1).cpu().numpy()
			cosine_similarities.extend(cos_sim)
			# if bidx % print_every == 0 or bidx == num_batches - 1:
			# 	print(f"  Processed {bidx+1}/{num_batches} batches")
	avg_val_loss = total_loss / num_batches
	all_image_embeds = torch.cat(all_image_embeds, dim=0)
	all_text_embeds = torch.cat(all_text_embeds, dim=0)

	img2txt_topk_accuracy = {k: 0.0 for k in i2t_valid_k_values}
	txt2img_topk_accuracy = {k: 0.0 for k in topK_values}

	print("Computing image-to-text retrieval metrics...")
	num_chunks = (total_samples + chunk_size - 1) // chunk_size
	img2txt_top1_correct = 0
	image_labels = []

	for bidx, (_, _, labels_indices) in enumerate(validation_loader):
		batch_size = len(labels_indices)
		unique_labels = len(set(labels_indices.tolist()))
		# print(f"Batch {bidx+1}: {unique_labels} unique labels out of {batch_size} samples")
		image_labels.extend(labels_indices.tolist())

	image_labels = torch.tensor(image_labels)
	for i in range(num_chunks):
		start_idx = i * chunk_size
		end_idx = min((i + 1) * chunk_size, total_samples)
		chunk_img_embeds = all_image_embeds[start_idx:end_idx].to(device)
		chunk_labels = image_labels[start_idx:end_idx].to(device)
		similarity = chunk_img_embeds @ class_text_embeddings.to(device).T
		ranks = similarity.argsort(dim=1, descending=True)
		rr_indices = ranks.eq(chunk_labels.view(-1, 1)).nonzero(as_tuple=True)[1] + 1
		rr_indices_inv = (1.0 / rr_indices).cpu().numpy()
		img2txt_mrr.extend(rr_indices_inv)
		for k in i2t_valid_k_values:
			topk_indices = similarity.topk(k, dim=1)[1]
			correct = (topk_indices == chunk_labels.unsqueeze(1)).any(dim=1).sum().item()
			img2txt_topk_accuracy[k] += correct
			if k == 1:
				img2txt_top1_correct += correct
		del chunk_img_embeds, similarity, chunk_labels
		torch.cuda.empty_cache()
		if (i + 1) % print_every == 0 or (i + 1) == num_chunks:
			print(f"  Processed {i+1}/{num_chunks} image chunks")
	img2txt_topk_accuracy = {k: v / total_samples for k, v in img2txt_topk_accuracy.items()}
	img2txt_acc = img2txt_top1_correct / total_samples

	print("Computing text-to-image retrieval metrics...")
	num_chunks = (n_classes + chunk_size - 1) // chunk_size
	txt2img_top1_correct = 0  # This will be replaced by txt2img_topk_accuracy[1]
	class_counts = torch.bincount(image_labels)
	
	print(f"Class distribution: {class_counts.tolist()}")
	for i in range(num_chunks):
		start_idx = i * chunk_size
		end_idx = min((i + 1) * chunk_size, n_classes)
		if end_idx <= start_idx:
			continue
		chunk_txt_embeds = class_text_embeddings[start_idx:end_idx].to(device)
		chunk_class_indices = torch.arange(start_idx, end_idx, device=device)
		all_topk_indices = {k: [] for k in topK_values}
		all_topk_values = {k: [] for k in topK_values}
		for j in range(0, total_samples, max_img_chunk):
			j_end = min(j + max_img_chunk, total_samples)
			img_subchunk = all_image_embeds[j:j_end].to(device)
			img_labels_subchunk = image_labels[j:j_end].to(device)
			similarity = chunk_txt_embeds @ img_subchunk.T
			for k in topK_values:
				if j == 0:
					topk_vals, topk_idxs = similarity.topk(min(k, j_end - j), dim=1)
					topk_idxs = topk_idxs + j
					all_topk_indices[k] = topk_idxs
					all_topk_values[k] = topk_vals
				else:
					current_topk_vals, current_topk_idxs = similarity.topk(min(k, j_end - j), dim=1)
					current_topk_idxs = current_topk_idxs + j
					combined_vals = torch.cat([all_topk_values[k], current_topk_vals], dim=1)
					combined_idxs = torch.cat([all_topk_indices[k], current_topk_idxs], dim=1)
					topk_vals, topk_indices = combined_vals.topk(min(k, combined_vals.size(1)), dim=1)
					batch_indices = torch.arange(topk_indices.size(0), device=device).unsqueeze(1)
					batch_indices = batch_indices.expand(-1, topk_indices.size(1))
					new_topk_idxs = combined_idxs[batch_indices, topk_indices]
					all_topk_indices[k] = new_topk_idxs
					all_topk_values[k] = topk_vals
			del img_subchunk, similarity, img_labels_subchunk
			torch.cuda.empty_cache()
		
		# Compute micro-average precision@K (equal weight per class)
		for k in topK_values:
			precisions = []
			for c_idx, class_idx in enumerate(chunk_class_indices):
				topk_indices_cpu = all_topk_indices[k][c_idx].cpu()
				retrieved_labels = image_labels[topk_indices_cpu].to(device)
				relevant_count = class_counts[class_idx].item()
				correct = (retrieved_labels == class_idx).sum().item()
				precision = correct / k if relevant_count > 0 else 0.0
				precisions.append(precision)
			# Micro-average: equal weight per class
			avg_precision = sum(precisions) / len(precisions) if precisions else 0.0
			txt2img_topk_accuracy[k] += avg_precision
		del chunk_txt_embeds, all_topk_indices, all_topk_values
		torch.cuda.empty_cache()
		if (i + 1) % print_every == 0 or (i + 1) == num_chunks:
			print(f"  Processed {i+1}/{num_chunks} text chunks")
	txt2img_topk_accuracy = {k: v for k, v in txt2img_topk_accuracy.items()}  # Micro-averaged
	txt2img_acc = txt2img_topk_accuracy[1]  # Align with K=1 precision (top-1 accuracy)
	mean_reciprocal_rank_full = float(np.mean(img2txt_mrr)) if img2txt_mrr else 0.0
	cosine_sim_mean = float(np.mean(cosine_similarities)) if cosine_similarities else 0.0
	
	metrics = {
		"val_loss": float(avg_val_loss),
		"img2txt_acc": float(img2txt_acc),
		"txt2img_acc": float(txt2img_acc),
		"img2txt_topk_acc": {str(k): float(v) for k, v in img2txt_topk_accuracy.items()},
		"txt2img_topk_acc": {str(k): float(v) for k, v in txt2img_topk_accuracy.items()},
		"mean_reciprocal_rank": mean_reciprocal_rank_full,
		"cosine_similarity": cosine_sim_mean,
	}
	print(f"Elapsed_t: {time.time()-start_time:.1f} sec".center(150, "-"))
	return metrics

def get_validation_metrics_old(
		model: torch.nn.Module,
		validation_loader: torch.utils.data.DataLoader,
		criterion: torch.nn.Module,
		device: str,
		topK_values: List[int],
		cache_dir: str,
		finetune_strategy: str = None,
		chunk_size: int = 1024,
		verbose: bool = True,
		max_in_batch_samples: Optional[int] = None,
		force_recompute: bool = False,
		embeddings_cache: tuple = None,
		lora_params: Optional[Dict] = None,
		is_training: bool = False,
		model_hash: str = None,
	) -> Dict:
	model.eval()
	torch.cuda.empty_cache()
	start_time = time.time()
	
	if finetune_strategy is None:
		finetune_strategy = "pretrained"
	
	model_class_name = model.__class__.__name__
	model_arch_name = getattr(model, 'name', 'unknown_arch')
	try:
		class_names = validation_loader.dataset.dataset.classes
	except AttributeError:
		class_names = validation_loader.dataset.unique_labels
	
	dataset_name = getattr(validation_loader, 'name', 'unknown_dataset')
	num_workers = getattr(validation_loader, 'num_workers', 'unknown_num_workers')
	n_classes = len(class_names)
	
	# Construct cache file name with model_hash
	cache_file = os.path.join(
		cache_dir,
		f"{dataset_name}_"
		f"{finetune_strategy}_"
		f"bs_{validation_loader.batch_size}_"
		f"nw_{num_workers}_"
		f"{model_class_name}_"
		f"{re.sub(r'[/@]', '_', model_arch_name)}_"
		f"validation_embeddings.pt"
	)
	if model_hash:
		cache_file = cache_file.replace(".pt", f"_{model_hash}.pt")
	
	# Step 1: Compute in-batch metrics
	in_batch_metrics = None
	if max_in_batch_samples is not None:
		in_batch_start = time.time()
		if verbose:
			print(f"Using {max_in_batch_samples} samples for in-batch metrics computation.")
		in_batch_metrics = compute_direct_in_batch_metrics(
			model=model,
			validation_loader=validation_loader,
			criterion=criterion,
			device=device,
			topK_values=topK_values,
			max_samples=max_in_batch_samples
		)
		if verbose:
			print(f"Direct in-batch metrics computed in {time.time() - in_batch_start:.1f} sec")
	else:
		if verbose:
			print("Skipping in-batch metrics computation (max_in_batch_samples is None).")
	
	# Step 2: Load or compute image embeddings
	cache_loaded = False
	all_image_embeds = None
	all_labels = None
	
	if not is_training and embeddings_cache is not None:
			if not isinstance(embeddings_cache, tuple) or len(embeddings_cache) < 2:
					raise ValueError("embeddings_cache must be a tuple of (image_embeds, labels, ...)")
			all_image_embeds, _ = embeddings_cache
			all_labels = torch.tensor([validation_loader.dataset.labels_int[i] for i in range(len(validation_loader.dataset))], device='cpu')
			cache_loaded = True
			if verbose:
					print("Using precomputed embeddings from embeddings_cache")
					print(f"all_image_embeds shape: {all_image_embeds.shape}, dtype: {all_image_embeds.dtype}")
					print(f"all_labels shape: {all_labels.shape}, dtype: {all_labels.dtype}")
	elif not is_training and os.path.exists(cache_file) and not force_recompute:
			if verbose:
					print(f"Loading cached embeddings from {cache_file}")
			try:
					cache_start = time.time()
					cached = torch.load(cache_file, map_location='cpu')
					all_image_embeds = cached.get('image_embeds').to(device)
					all_labels = cached.get('labels').to(device)
					cache_loaded = True
					if verbose:
							print(f"Cache loaded in {time.time() - cache_start:.5f} sec")
			except Exception as e:
					if verbose:
							print(f"Error loading cache: {e}. Computing from scratch.")
					cache_loaded = False
	
	if not cache_loaded or all_image_embeds is None or is_training:
		if verbose:
			print(f"Computing embeddings from scratch Strategy: {finetune_strategy} Model: {model_class_name} Arch: {model_arch_name}...")
		all_image_embeds = []
		all_labels = []
		
		with torch.no_grad():
			for bidx, (images, tokenized_labels, labels_indices) in enumerate(tqdm(validation_loader, desc=f"Encoding images ({finetune_strategy})")):
				images = images.to(device, non_blocking=True) # images is already a batch (Shape: B x C x H x W)
				# ############# using chunk_size to save memory #############
				# for start in range(0, images.size(0), chunk_size):
				# 	end = min(start + chunk_size, images.size(0))
				# 	chunk_images = images[start:end]
				# 	with torch.amp.autocast(device_type=device.type, enabled=torch.cuda.is_available()):
				# 		image_embeds = model.encode_image(chunk_images)
				# 	image_embeds = F.normalize(image_embeds, dim=-1).to(torch.float32).cpu()
				# 	all_image_embeds.append(image_embeds)
				# ############# using chunk_size to save memory #############
				with torch.amp.autocast(device_type=device.type, enabled=torch.cuda.is_available()):
					image_embeds = model.encode_image(images)
					image_embeds = F.normalize(image_embeds, dim=-1)
				image_embeds_cpu = image_embeds.to(torch.float32).cpu()
				all_image_embeds.append(image_embeds_cpu)
				all_labels.extend(labels_indices.cpu().tolist())
				del images, image_embeds, image_embeds_cpu
				torch.cuda.empty_cache()
		
		all_image_embeds = torch.cat(all_image_embeds, dim=0)
		all_labels = torch.tensor(all_labels, device='cpu')
		
		if not is_training:
			try:
				cache_content = {'image_embeds': all_image_embeds, 'labels': all_labels}
				torch.save(cache_content, cache_file)
				if verbose: print(f"Saved embeddings to {cache_file}")
			except Exception as e:
				if verbose: print(f"Warning: Failed to save cache: {e}")
	
	# Step 3: Compute class text embeddings
	with torch.no_grad():
		text_inputs = clip.tokenize(class_names).to(device, non_blocking=True)
		with torch.amp.autocast(device_type=device.type, enabled=torch.cuda.is_available()):
			class_text_embeds = model.encode_text(text_inputs)
		class_text_embeds = F.normalize(class_text_embeds, dim=-1).to(torch.float32).cpu()
	
	# Step 4: Compute similarity matrices
	device_image_embeds = all_image_embeds.to(device, dtype=torch.float32)
	device_class_text_embeds = class_text_embeds.to(device, dtype=torch.float32)
	device_labels = all_labels.to(device)
	
	i2t_similarity = device_image_embeds @ device_class_text_embeds.T
	t2i_similarity = device_class_text_embeds @ device_image_embeds.T

	# Step 5: Compute full-set metrics
	full_set_start = time.time()
	full_metrics = compute_full_set_metrics_from_cache(
		i2t_similarity=i2t_similarity,
		t2i_similarity=t2i_similarity,
		labels=device_labels,
		n_classes=n_classes,
		topK_values=topK_values,
		device=device
	)
	if verbose: print(f"Full-set validation metrics computed in {time.time() - full_set_start:.3f} sec")
	
	# Step 6: Compute retrieval metrics
	retrieval_start = time.time()
	cache_key_base = f"{dataset_name}_{finetune_strategy}_{model.__class__.__name__}_{re.sub(r'[/@]', '_', model.name)}"
	if lora_params is not None:
			cache_key_base += f"_lora_rank_{lora_params['lora_rank']}_lora_alpha_{lora_params['lora_alpha']}_lora_dropout_{lora_params['lora_dropout']}"
	
	img2txt_metrics = compute_retrieval_metrics_from_similarity(
			similarity_matrix=i2t_similarity,
			query_labels=device_labels,
			candidate_labels=torch.arange(n_classes, device=device),
			topK_values=topK_values,
			mode="Image-to-Text",
			max_k=n_classes,
			cache_dir=cache_dir,
			cache_key=f"{cache_key_base}_img2txt",
			is_training=is_training,
			verbose=verbose,
	)
	
	class_counts = torch.bincount(device_labels, minlength=n_classes)
	txt2img_metrics = compute_retrieval_metrics_from_similarity(
		similarity_matrix=t2i_similarity,
		query_labels=torch.arange(n_classes, device=device),
		candidate_labels=device_labels,
		topK_values=topK_values,
		mode="Text-to-Image",
		class_counts=class_counts,
		cache_dir=cache_dir,
		cache_key=f"{cache_key_base}_txt2img",
		is_training=is_training,
		verbose=verbose,
	)
	
	if verbose: print(f"Retrieval metrics computed in {time.time() - retrieval_start:.5f} sec")
	
	# Step 7: Return results
	result = {
		"in_batch_metrics": in_batch_metrics,
		"full_metrics": full_metrics,
		"img2txt_metrics": img2txt_metrics,
		"txt2img_metrics": txt2img_metrics
	}
	
	if verbose: print(f"Validation evaluation completed in {time.time() - start_time:.3f} sec")
	
	return result



def plot_image_to_texts_separate_horizontal_bars(
		models: dict,
		validation_loader: DataLoader,
		preprocess,
		img_path: str,
		topk: int,
		device: str,
		results_dir: str,
		figure_size=(15, 6),  # Adjusted for multiple subplots
		dpi: int = 300,  # Increased for publication quality
):
		dataset_name = getattr(validation_loader, 'name', 'unknown_dataset')
		print(f"num_models: {len(models)}")
		
		# Prepare labels
		try:
			labels = validation_loader.dataset.dataset.classes
		except AttributeError:
			labels = validation_loader.dataset.unique_labels
		n_labels = len(labels)
		if topk > n_labels:
				print(f"ERROR: requested Top-{topk} labeling is greater than number of labels ({n_labels}) => EXIT...")
				return
		tokenized_labels_tensor = clip.tokenize(texts=labels).to(device)
		
		# Load and preprocess image
		try:
				img = Image.open(img_path).convert("RGB")
		except FileNotFoundError:
				try:
						response = requests.get(img_path)
						response.raise_for_status()
						img = Image.open(BytesIO(response.content)).convert("RGB")
				except requests.exceptions.RequestException as e:
						print(f"ERROR: failed to load image from {img_path} => {e}")
						return
		image_tensor = preprocess(img).unsqueeze(0).to(device)

		# Compute predictions for each model
		model_predictions = {}
		model_topk_labels = {}
		model_topk_probs = {}
		for model_name, model in models.items():
				model.eval()
				print(f"[Image-to-text(s)] {model_name} Zero-Shot Image Classification of image: {img_path}".center(200, " "))
				t0 = time.time()
				with torch.no_grad():
						image_features = model.encode_image(image_tensor)
						labels_features = model.encode_text(tokenized_labels_tensor)
						image_features /= image_features.norm(dim=-1, keepdim=True)
						labels_features /= labels_features.norm(dim=-1, keepdim=True)
						similarities = (100.0 * image_features @ labels_features.T).softmax(dim=-1)
				
				# Store full probabilities for all labels
				all_probs = similarities.squeeze().cpu().numpy()
				model_predictions[model_name] = all_probs
				
				# Get top-k labels and probabilities for this model
				topk_pred_probs, topk_pred_labels_idx = similarities.topk(topk, dim=-1)
				topk_pred_probs = topk_pred_probs.squeeze().cpu().numpy()
				topk_pred_indices = topk_pred_labels_idx.squeeze().cpu().numpy()
				topk_pred_labels = [labels[i] for i in topk_pred_indices]
				
				# Sort by descending probability
				sorted_indices = np.argsort(topk_pred_probs)[::-1]
				model_topk_labels[model_name] = [topk_pred_labels[i] for i in sorted_indices]
				model_topk_probs[model_name] = topk_pred_probs[sorted_indices]
				print(f"Top-{topk} predicted labels for {model_name}: {model_topk_labels[model_name]}")
				print(f"Elapsed_t: {time.time()-t0:.3f} sec".center(160, "-"))

		# Create subplot grid: 1 row, (1 + len(models)) columns
		num_models = len(models)
		# Adjust figure size dynamically to ensure balanced proportions
		subplot_width = 3  # Approximate width per subplot (in inches)
		fig_width = subplot_width * (1 + num_models)
		fig_height = max(4, topk * 1.2)  # Adjust height based on number of labels
		fig = plt.figure(figsize=(fig_width, fig_height), dpi=dpi)
		gs = gridspec.GridSpec(1, 1 + num_models, width_ratios=[1] * (1 + num_models), wspace=0.1)

		# # Add a suptitle for the entire figure
		# fig.suptitle(
		# 		f"Top-{topk} Predicted Labels for Query Image Across Models",
		# 		fontsize=16, fontweight='bold', y=1.05
		# )

		# Subplot 1: Query Image
		ax0 = plt.subplot(gs[0])
		ax0.imshow(img)
		ax0.axis('off')
		ax0.set_title("Query Image", fontsize=14, fontweight='bold', pad=10)

		# Define colors consistent with plot_comparison_metrics_split/merged
		strategy_colors = {'full': '#0058a5', 'lora': '#f58320be', 'progressive': '#cc40df'}  # Blue, Orange, Purple
		pretrained_colors = {'ViT-B/32': '#745555', 'ViT-B/16': '#9467bd', 'ViT-L/14': '#e377c2', 'ViT-L/14@336px': '#7f7f7f'}
		pretrained_model_arch = models.get("pretrained").name
		colors = [pretrained_colors.get(pretrained_model_arch, '#000000')] + list(strategy_colors.values())
		print(f"colors: {colors}")

		# Subplots for each model
		model_names = list(models.keys())
		axes = []
		# Create subplots iteratively to avoid referencing 'axes' before assignment
		for model_idx in range(num_models):
				if model_idx == 0:
						# First subplot shares x-axis with ax0 (image subplot)
						ax = plt.subplot(gs[model_idx + 1])
				else:
						# Subsequent subplots share x-axis with the first model subplot (axes[0])
						ax = plt.subplot(gs[model_idx + 1], sharex=axes[0])
				axes.append(ax)

		for model_idx, (model_name, ax) in enumerate(zip(model_names, axes)):
				y_pos = np.arange(topk)
				sorted_probs = model_topk_probs[model_name]
				sorted_labels = model_topk_labels[model_name]

				# Plot horizontal bars
				bars = ax.barh(
						y_pos,
						sorted_probs,
						color=colors[model_idx],
						edgecolor='white',
						alpha=0.85,
				)
				ax.invert_yaxis()  # Highest probs on top
				# Add y-axis labels (predicted labels)
				ax.set_yticks(y_pos)
				ax.set_yticklabels([label.replace('_', ' ').title() for label in sorted_labels], fontsize=10)
				ax.set_xlim(0, 1)
				# Only set xlabel on the last subplot
				if model_idx == num_models - 1:
						ax.set_xlabel("Probability", fontsize=12, labelpad=10)
				# Add model architecture to pretrained title
				if model_name == "pretrained":
						ax.set_title(f"{model_name.capitalize()} {pretrained_model_arch}", fontsize=14, fontweight='bold', pad=10)
				else:
						ax.set_title(
								model_name.split('_')[-1].replace('finetune', '').capitalize(),
								fontsize=14, fontweight='bold', pad=10
						)
				ax.grid(True, axis='x', linestyle='--', alpha=0.3, color='black')  # Subtler grid
				ax.tick_params(axis='x', labelsize=10)

				# Annotate bars with only the probabilities
				for i, prob in enumerate(sorted_probs):
						ax.text(
								prob + 0.02,
								i,
								f"{prob:.2f}",
								va='center',
								fontsize=10,
								color='black',
								fontweight='bold',
						)

				for spine in ax.spines.values():
						spine.set_color('black')

		plt.tight_layout()

		# Save plot
		img_hash = hashlib.sha256(img_path.encode()).hexdigest()[:8]
		file_name = os.path.join(
				results_dir,
				f'{dataset_name}_Top{topk}_labels_{img_hash}_dataset_separate_bar_image_to_text.png'
		)
		plt.savefig(file_name, bbox_inches='tight', dpi=dpi)
		plt.close()
		print(f"Saved visualization to: {file_name}")

########################### Grok for evaluation
def get_validation_metrics(
    model: torch.nn.Module,
    validation_loader: DataLoader,
    criterion: torch.nn.Module,
    device: str,
    topK_values: List[int],
    finetune_strategy: str,
    cache_dir: str,
    chunk_size: int = 1024,
    verbose: bool = True
) -> Dict:
    """
    Evaluates a CLIP model on a validation set, handling device and dtype consistency.
    """
    model.eval()
    torch.cuda.empty_cache()
    start_time = time.time()

    # Convert string device to torch.device
    if isinstance(device, str):
        device = torch.device(device)

    num_batches = len(validation_loader)
    total_samples = len(validation_loader.dataset)
    try:
        class_names = validation_loader.dataset.dataset.classes
    except:
        class_names = validation_loader.dataset.unique_labels
    n_classes = len(class_names)

    # Log class information
    if verbose:
        print(f"Number of classes: {n_classes}, Class names: {class_names}")

    cache_file = os.path.join(
        cache_dir,
        f"validation_embeddings_{finetune_strategy}_bs_{validation_loader.batch_size}_{model.__class__.__name__}_{re.sub(r'[/@]', '', model.name)}.pt"
    )

    # Initialize metrics
    in_batch_loss = 0.0
    img2txt_correct = 0
    txt2img_correct = 0
    img2txt_topk_correct = {k: 0 for k in topK_values}
    txt2img_topk_correct = {k: 0 for k in topK_values}
    cosine_similarities = []
    full_loss = 0.0

    cache_exists = os.path.exists(cache_file)

    if cache_exists:
        if verbose:
            print(f"Loading cached embeddings from {cache_file}")
        cached = torch.load(cache_file, map_location='cpu')
        all_image_embeds = cached['image_embeds']
        all_text_embeds = cached['text_embeds']
        all_labels = cached['labels']
        class_text_embeds = cached['class_text_embeds']

        # Validate cached labels
        if not (all_labels.min() >= 0 and all_labels.max() < n_classes):
            raise ValueError(
                f"Cached labels contain invalid indices. Expected range [0, {n_classes-1}], "
                f"but found min={all_labels.min()}, max={all_labels.max()}"
            )

        with torch.no_grad():
            # Pre-compute text embeddings for all classes
            text_inputs = clip.tokenize(class_names).to(device, non_blocking=True)
            with torch.amp.autocast(device_type=device.type, enabled=True):
                class_text_embeds = model.encode_text(text_inputs)
            class_text_embeds = F.normalize(class_text_embeds, dim=-1).cpu()
            
            for bidx, (images, tokenized_labels, labels_indices) in enumerate(validation_loader):
                batch_size = images.size(0)
                # Validate labels_indices for the batch
                if not (labels_indices.min() >= 0 and labels_indices.max() < n_classes):
                    raise ValueError(
                        f"Invalid label indices in batch {bidx+1}: "
                        f"Expected range [0, {n_classes-1}], but found min={labels_indices.min()}, "
                        f"max={labels_indices.max()}"
                    )

                for start in range(0, batch_size, chunk_size):
                    end = min(start + chunk_size, batch_size)
                    chunk_images = images[start:end].to(device, non_blocking=True)
                    chunk_texts = tokenized_labels[start:end].to(device, non_blocking=True)
                    chunk_labels = labels_indices[start:end].to(device, non_blocking=True)
                    chunk_size_actual = end - start

                    # For contrastive loss, use indices within the batch
                    batch_indices = torch.arange(chunk_size_actual, device=device)

                    with torch.amp.autocast(device_type=device.type, enabled=True):
                        # Get image and text embeddings
                        image_embeds = model.encode_image(chunk_images)
                        text_embeds = model.encode_text(chunk_texts)
                        
                        # Normalize embeddings
                        image_embeds = F.normalize(image_embeds, dim=-1)
                        text_embeds = F.normalize(text_embeds, dim=-1)
                        
                        # Compute in-batch contrastive logits
                        logits_per_image = image_embeds @ text_embeds.T
                        logits_per_text = logits_per_image.T
                        
                        # Compute contrastive loss using batch indices
                        loss_img = criterion(logits_per_image, batch_indices)
                        loss_txt = criterion(logits_per_text, batch_indices)

                    # Compute batch loss
                    batch_loss = 0.5 * (loss_img.item() + loss_txt.item())
                    in_batch_loss += batch_loss * (chunk_size_actual / batch_size)
                    full_loss += batch_loss * (chunk_size_actual / total_samples)

                    # Compute in-batch accuracy
                    in_batch_img2txt_pred = logits_per_image.argmax(dim=1)
                    in_batch_txt2img_pred = logits_per_text.argmax(dim=1)
                    img2txt_correct += (in_batch_img2txt_pred == batch_indices).sum().item()
                    txt2img_correct += (in_batch_txt2img_pred == batch_indices).sum().item()

                    # Compute top-k accuracy
                    for k in topK_values:
                        if k <= chunk_size_actual:
                            topk_img2txt = logits_per_image.topk(k, dim=1)[1]
                            topk_txt2img = logits_per_text.topk(k, dim=1)[1]
                            img2txt_topk_correct[k] += sum(batch_indices[i].item() in topk_img2txt[i] for i in range(chunk_size_actual))
                            txt2img_topk_correct[k] += sum(batch_indices[i].item() in topk_txt2img[i] for i in range(chunk_size_actual))

                    # Cosine similarity between paired embeddings
                    cos_sim = F.cosine_similarity(image_embeds, text_embeds, dim=-1).cpu().numpy()
                    cosine_similarities.extend(cos_sim)

                if verbose and ((bidx + 1) % 100 == 0 or bidx + 1 == num_batches):
                    print(f"Processed {bidx + 1}/{num_batches} batches for loss recomputation")
    else:
        # Code path for when cache doesn't exist - collect and save embeddings
        image_embeds_list = []
        text_embeds_list = []
        labels_list = []
        
        with torch.no_grad():
            # Pre-compute text embeddings for all classes
            text_inputs = clip.tokenize(class_names).to(device, non_blocking=True)
            with torch.amp.autocast(device_type=device.type, enabled=True):
                class_text_embeds = model.encode_text(text_inputs)
            class_text_embeds = F.normalize(class_text_embeds, dim=-1).cpu()

            for bidx, (images, tokenized_labels, labels_indices) in enumerate(validation_loader):
                batch_size = images.size(0)
                # Validate labels_indices
                if not (labels_indices.min() >= 0 and labels_indices.max() < n_classes):
                    raise ValueError(
                        f"Invalid label indices in batch {bidx+1}: "
                        f"Expected range [0, {n_classes-1}], but found min={labels_indices.min()}, "
                        f"max={labels_indices.max()}"
                    )

                for start in range(0, batch_size, chunk_size):
                    end = min(start + chunk_size, batch_size)
                    chunk_images = images[start:end].to(device, non_blocking=True)
                    chunk_texts = tokenized_labels[start:end].to(device, non_blocking=True)
                    chunk_labels = labels_indices[start:end].to(device, non_blocking=True)
                    chunk_size_actual = end - start

                    # For contrastive loss, use batch indices
                    batch_indices = torch.arange(chunk_size_actual, device=device)

                    with torch.amp.autocast(device_type=device.type, enabled=True):
                        # Get image and text embeddings
                        image_embeds = model.encode_image(chunk_images)
                        text_embeds = model.encode_text(chunk_texts)
                        
                        # Normalize embeddings
                        image_embeds = F.normalize(image_embeds, dim=-1)
                        text_embeds = F.normalize(text_embeds, dim=-1)
                        
                        # Compute in-batch contrastive logits
                        logits_per_image = image_embeds @ text_embeds.T
                        logits_per_text = logits_per_image.T
                        
                        # Compute contrastive loss
                        loss_img = criterion(logits_per_image, batch_indices)
                        loss_txt = criterion(logits_per_text, batch_indices)

                    # Compute batch loss
                    batch_loss = 0.5 * (loss_img.item() + loss_txt.item())
                    in_batch_loss += batch_loss * (chunk_size_actual / batch_size)
                    full_loss += batch_loss * (chunk_size_actual / total_samples)

                    # Compute in-batch accuracy
                    in_batch_img2txt_pred = logits_per_image.argmax(dim=1)
                    in_batch_txt2img_pred = logits_per_text.argmax(dim=1)
                    img2txt_correct += (in_batch_img2txt_pred == batch_indices).sum().item()
                    txt2img_correct += (in_batch_txt2img_pred == batch_indices).sum().item()

                    # Compute top-k accuracy
                    for k in topK_values:
                        if k <= chunk_size_actual:
                            topk_img2txt = logits_per_image.topk(k, dim=1)[1]
                            topk_txt2img = logits_per_text.topk(k, dim=1)[1]
                            img2txt_topk_correct[k] += sum(batch_indices[i].item() in topk_img2txt[i] for i in range(chunk_size_actual))
                            txt2img_topk_correct[k] += sum(batch_indices[i].item() in topk_txt2img[i] for i in range(chunk_size_actual))

                    # Store embeddings and labels for full-set evaluation
                    image_embeds_list.append(image_embeds.cpu())
                    text_embeds_list.append(text_embeds.cpu())
                    labels_list.extend(chunk_labels.cpu().tolist())

                    # Cosine similarity between paired embeddings
                    cos_sim = F.cosine_similarity(image_embeds, text_embeds, dim=-1).cpu().numpy()
                    cosine_similarities.extend(cos_sim)

                if verbose and ((bidx + 1) % 100 == 0 or bidx + 1 == num_batches):
                    print(f"Processed {bidx + 1}/{num_batches} batches")

            # Concatenate all embeddings
            all_image_embeds = torch.cat(image_embeds_list, dim=0)
            all_text_embeds = torch.cat(text_embeds_list, dim=0)
            all_labels = torch.tensor(labels_list)

            # Validate all_labels before saving
            if not (all_labels.min() >= 0 and all_labels.max() < n_classes):
                raise ValueError(
                    f"Invalid label indices in collected labels: "
                    f"Expected range [0, {n_classes-1}], but found min={all_labels.min()}, "
                    f"max={all_labels.max()}"
                )

            # Save embeddings to cache
            os.makedirs(os.path.dirname(cache_file), exist_ok=True)
            torch.save({
                'image_embeds': all_image_embeds,
                'text_embeds': all_text_embeds,
                'labels': all_labels,
                'class_text_embeds': class_text_embeds,
            }, cache_file)
            if verbose:
                print(f"Saved embeddings to {cache_file}")

    # In-batch metrics
    in_batch_metrics = {
        "val_loss": in_batch_loss / num_batches,
        "img2txt_acc": img2txt_correct / total_samples,
        "txt2img_acc": txt2img_correct / total_samples,
        "img2txt_topk_acc": {str(k): v / total_samples for k, v in img2txt_topk_correct.items()},
        "txt2img_topk_acc": {str(k): v / total_samples for k, v in txt2img_topk_correct.items()},
        "cosine_similarity": float(np.mean(cosine_similarities)) if cosine_similarities else 0.0
    }

    # Full-set metrics (class-based) - CRITICAL: Handle device and dtype consistently
    # Move tensors to GPU with consistent type (float32)
    all_image_embeds_gpu = all_image_embeds.to(device, dtype=torch.float32)
    class_text_embeds_gpu = class_text_embeds.to(device, dtype=torch.float32)
    all_labels_gpu = all_labels.to(device)
    
    # Calculate image-to-text similarity
    similarity_i2t = all_image_embeds_gpu @ class_text_embeds_gpu.T
    img2txt_pred = similarity_i2t.argmax(dim=1)
    
    # Ensure tensors are on the same device for comparison
    img2txt_acc = (img2txt_pred == all_labels_gpu).float().mean().item()

    # Calculate image-to-text top-k accuracy
    img2txt_topk_acc = {}
    valid_k_values = [k for k in topK_values if k <= n_classes]
    for k in valid_k_values:
        topk_indices = similarity_i2t.topk(k, dim=1)[1]
        correct = (topk_indices == all_labels_gpu.unsqueeze(1)).any(dim=1)
        img2txt_topk_acc[k] = correct.float().mean().item()

    # Calculate text-to-image similarity
    similarity_t2i = class_text_embeds_gpu @ all_image_embeds_gpu.T
    txt2img_topk_acc = {}
    
    # Create class index tensor on the same device
    class_indices = torch.arange(n_classes, device=device)
    
    # Calculate text-to-image accuracy
    txt2img_acc = similarity_t2i.argmax(dim=1).eq(class_indices).float().mean().item()
    
    # Calculate text-to-image top-k accuracy
    for k in topK_values:
        if k > total_samples:
            txt2img_topk_acc[k] = 0.0  # Skip if k exceeds available samples
            continue
            
        topk_indices = similarity_t2i.topk(k, dim=1)[1]
        correct = 0
        for i in range(n_classes):
            # Get labels of top-k retrieved images
            retrieved_labels = all_labels_gpu[topk_indices[i]]
            # Check if class i is in retrieved labels
            if (retrieved_labels == i).any().item():
                correct += 1
        txt2img_topk_acc[k] = correct / n_classes

    # Calculate mean reciprocal rank
    ranks = similarity_i2t.argsort(dim=1, descending=True)
    rr_indices = ranks.eq(all_labels_gpu.view(-1, 1)).nonzero(as_tuple=True)[1] + 1
    img2txt_mrr = (1.0 / rr_indices.float()).mean().item()

    # Construct full metrics dictionary
    full_metrics = {
        "val_loss": full_loss,
        "img2txt_acc": img2txt_acc,
        "txt2img_acc": txt2img_acc,
        "img2txt_topk_acc": {str(k): v for k, v in img2txt_topk_acc.items()},
        "txt2img_topk_acc": {str(k): v for k, v in txt2img_topk_acc.items()},
        "mean_reciprocal_rank": img2txt_mrr,
        "cosine_similarity": in_batch_metrics["cosine_similarity"]
    }

    # Retrieval metrics
    class_counts = torch.bincount(all_labels, minlength=n_classes).to(device)
    
    # All tensors should now be on the device with consistent dtype
    img2txt_metrics = get_retrieval_metrics(
        similarity_matrix=similarity_i2t,
        query_labels=all_labels_gpu,
        candidate_labels=class_indices,
        topK_values=topK_values,
        mode="Image-to-Text",
        class_counts=None,
        max_k=n_classes
    )
    
    txt2img_metrics = get_retrieval_metrics(
        similarity_matrix=similarity_t2i,
        query_labels=class_indices,
        candidate_labels=all_labels_gpu,
        topK_values=topK_values,
        mode="Text-to-Image",
        class_counts=class_counts,
        max_k=None
    )

    if verbose:
        elapsed = time.time() - start_time
        print(f"Evaluation completed in {elapsed:.2f} seconds")

    # Free GPU memory
    del all_image_embeds_gpu, class_text_embeds_gpu, all_labels_gpu
    del similarity_i2t, similarity_t2i
    torch.cuda.empty_cache()

    return {
        "in_batch_metrics": in_batch_metrics,
        "full_metrics": full_metrics,
        "img2txt_metrics": img2txt_metrics,
        "txt2img_metrics": txt2img_metrics
    }

def compute_in_batch_metrics(
		validation_loader: DataLoader,
		image_embeds: torch.Tensor,
		text_embeds: torch.Tensor,
		labels: torch.Tensor,
		total_loss: float,
		num_batches: int,
		total_samples: int,
		topK_values: List[int],
		n_classes: int,
		device: str,
		cosine_similarities: List[float]
) -> Dict:
		"""
		Compute in-batch metrics including loss, accuracy, and top-K accuracy using updated embeddings.
		"""
		avg_loss = total_loss / num_batches
		valid_k_values = [k for k in topK_values if k <= n_classes]

		img2txt_topk_acc = {k: 0 for k in valid_k_values}
		txt2img_topk_acc = {k: 0 for k in topK_values}
		img2txt_correct = 0
		txt2img_correct = 0

		# Process embeddings in chunks to simulate batch-wise computation
		batch_size = validation_loader.batch_size
		for start in range(0, total_samples, batch_size):
				end = min(start + batch_size, total_samples)
				chunk_img_embeds = image_embeds[start:end].to(device)
				chunk_txt_embeds = text_embeds[start:end].to(device)
				chunk_labels = labels[start:end].to(device)
				chunk_size = end - start

				similarity = chunk_img_embeds @ chunk_txt_embeds.T
				img2txt_pred = similarity.argmax(dim=1)
				txt2img_pred = similarity.T.argmax(dim=1)

				for i in range(chunk_size):
						pred_label = chunk_labels[img2txt_pred[i]].item()
						true_label = chunk_labels[i].item()
						if pred_label == true_label:
								img2txt_correct += 1
						pred_label = chunk_labels[txt2img_pred[i]].item()
						if pred_label == true_label:
								txt2img_correct += 1

				for k in valid_k_values:
						topk_img2txt = similarity.topk(min(k, chunk_size), dim=1)[1]
						for i in range(chunk_size):
								topk_labels = chunk_labels[topk_img2txt[i]].cpu()
								if chunk_labels[i].item() in topk_labels:
										img2txt_topk_acc[k] += 1
						topk_txt2img = similarity.T.topk(min(k, chunk_size), dim=1)[1]
						for i in range(chunk_size):
								topk_labels = chunk_labels[topk_txt2img[i]].cpu()
								if chunk_labels[i].item() in topk_labels:
										txt2img_topk_acc[k] += 1

		img2txt_acc = img2txt_correct / total_samples
		txt2img_acc = txt2img_correct / total_samples
		img2txt_topk_acc = {k: v / total_samples for k, v in img2txt_topk_acc.items()}
		txt2img_topk_acc = {k: v / total_samples for k, v in txt2img_topk_acc.items()}

		return {
				"val_loss": float(avg_loss),
				"img2txt_acc": float(img2txt_acc),
				"txt2img_acc": float(txt2img_acc),
				"img2txt_topk_acc": {str(k): float(v) for k, v in img2txt_topk_acc.items()},
				"txt2img_topk_acc": {str(k): float(v) for k, v in txt2img_topk_acc.items()},
				"cosine_similarity": float(np.mean(cosine_similarities)) if cosine_similarities else 0.0
		}

def compute_full_metrics(
		image_embeds: torch.Tensor,
		text_embeds: torch.Tensor,
		labels: torch.Tensor,
		class_text_embeds: torch.Tensor,
		total_loss: float,
		num_batches: int,
		total_samples: int,
		topK_values: List[int],
		n_classes: int,
		device: str,
		cosine_similarities: List[float]
) -> Dict:
		"""
		Compute full-set metrics including loss, accuracy, top-K accuracy, and MRR using updated embeddings.
		"""
		avg_loss = total_loss / num_batches
		valid_k_values = [k for k in topK_values if k <= n_classes]

		# Image-to-text metrics
		similarity = image_embeds.to(device) @ class_text_embeds.to(device).T
		img2txt_pred = similarity.argmax(dim=1)
		img2txt_acc = (img2txt_pred.cpu() == labels).float().mean().item()

		img2txt_topk_acc = {}
		img2txt_mrr = []
		for k in valid_k_values:
				topk_indices = similarity.topk(k, dim=1)[1]
				correct = (topk_indices == labels.unsqueeze(1).to(device)).any(dim=1)
				img2txt_topk_acc[k] = correct.float().mean().item()

				ranks = similarity.argsort(dim=1, descending=True)
				rr_indices = ranks.eq(labels.view(-1, 1).to(device)).nonzero(as_tuple=True)[1] + 1
				img2txt_mrr.extend((1.0 / rr_indices.float()).cpu().numpy())

		# Text-to-image metrics
		similarity_t2i = class_text_embeds.to(device) @ image_embeds.to(device).T
		txt2img_topk_acc = {}
		for k in topK_values:
				topk_indices = similarity_t2i.topk(k, dim=1)[1].cpu()
				correct = 0
				for i in range(n_classes):
						retrieved_labels = labels[topk_indices[i]]
						true_label = i
						if true_label in retrieved_labels:
								correct += 1
				txt2img_topk_acc[k] = correct / n_classes  # Micro-average precision per class
		txt2img_acc = txt2img_topk_acc.get(1, 0.0)

		return {
				"val_loss": float(avg_loss),
				"img2txt_acc": float(img2txt_acc),
				"txt2img_acc": float(txt2img_acc),
				"img2txt_topk_acc": {str(k): float(v) for k, v in img2txt_topk_acc.items()},
				"txt2img_topk_acc": {str(k): float(v) for k, v in txt2img_topk_acc.items()},
				"mean_reciprocal_rank": float(np.mean(img2txt_mrr)) if img2txt_mrr else 0.0,
				"cosine_similarity": float(np.mean(cosine_similarities)) if cosine_similarities else 0.0
		}

def compute_retrieval_metrics(
		image_embeds: torch.Tensor,
		text_embeds: torch.Tensor,
		labels: torch.Tensor,
		class_text_embeds: torch.Tensor,
		topK_values: List[int],
		n_classes: int,
		device: str
) -> Dict:
		"""
		Compute retrieval metrics (mP@K, mAP@K, Recall@K) using updated embeddings.
		"""
		similarity_i2t = image_embeds.to(device) @ class_text_embeds.to(device).T
		class_counts = torch.bincount(labels, minlength=n_classes)

		img2txt_metrics = get_retrieval_metrics(
				similarity_matrix=similarity_i2t,
				query_labels=labels,
				candidate_labels=torch.arange(n_classes),
				topK_values=topK_values,
				mode="Image-to-Text",
				class_counts=None,
				max_k=n_classes
		)

		similarity_t2i = class_text_embeds.to(device) @ image_embeds.to(device).T
		txt2img_metrics = get_retrieval_metrics(
				similarity_matrix=similarity_t2i,
				query_labels=torch.arange(n_classes),
				candidate_labels=labels,
				topK_values=topK_values,
				mode="Text-to-Image",
				class_counts=class_counts,
				max_k=None
		)

		return {"img2txt": img2txt_metrics, "txt2img": txt2img_metrics}

############################################################################################################################

def _clustering_(
	labels: List[List[str]],
	model_id: str,
	device: str = "cuda:0" if torch.cuda.is_available() else "cpu",
	clusters_fname: str = "clusters.csv",
	nc: int = None,
	n_jobs: int = -1,
	auto_tune: bool = True,
	verbose: bool = True,
):
	if verbose:
		print(f"\n[CLUSTERING] {len(labels)} {type(labels)} {type(labels[0])} labels")
		print(f"   ├─ model_id: {model_id}")
		print(f"   ├─ device: {device}")
		print(f"   └─ {labels[:5]}")

	print("\n[STEP 1] Deduplicating labels")
	documents = list()
	for doc in labels:
		if isinstance(doc, str):
			doc = ast.literal_eval(doc)
		documents.append(list(set(lbl for lbl in doc)))

	# make results deterministic & reproducible
	all_labels = sorted(set(label for doc in documents for label in doc))

	print(f"Total samples: {type(documents)} {len(documents)} {type(documents[0])}")
	print(f"Unique labels: {type(all_labels)} {len(all_labels)} {type(all_labels[0])}")
	print(f"Sample labels: {all_labels[:15]}")

	print(f"\n[STEP 2] Loading SentenceTransformer {model_id}")
	model = SentenceTransformer(
		model_name_or_path=model_id,
		cache_folder=cache_directory[os.getenv('USER')],
		token=os.getenv("HUGGINGFACE_TOKEN"),
	).to(device)

	print(f"Model loaded: {model_id} Parameters: {sum(p.numel() for p in model.parameters()):,}")

	print(f"\n[STEP 3] Encoding {len(all_labels)} labels into semantic space")
	X = model.encode(
		all_labels, 
		batch_size = 256 if len(all_labels) > 1000 else 32,
		show_progress_bar=False,
		convert_to_numpy=True,
		normalize_embeddings=True,
	)
	print(f"Embedding: {type(X)} {X.shape} sparsity: {np.count_nonzero(X) / np.prod(X.shape):.4f}")

	print(f"\n[STEP 4] Density-based clustering with HDBSCAN on semantic space for {X.shape[0]} labels")
	if auto_tune:
		print(f"Auto-tuning HDBSCAN parameters")
		n_boot = 3 if len(all_labels) > int(1e4) else 5
		result = autotune_hdbscan_params_opt(X=X, n_bootstrap=n_boot, n_jobs=n_jobs)
		hdb_labels = result['hdb_labels']
		min_cluster_size = result['params']['min_cluster_size']
		min_samples = result['params']['min_samples']
		cluster_selection_method = result['params']['cluster_selection_method']
		metric = result['params']['metric']
	else:
		min_cluster_size = 5
		min_samples = 2
		cluster_selection_method = "eom"
		metric = "euclidean"
	
	print(f"[HDBSCAN] input arguments:")
	print(f"   ├─ {type(X)} {X.shape} {X.dtype} {X.strides} {X.itemsize} {X.nbytes}")
	print(f"   ├─ min_cluster_size={min_cluster_size}")
	print(f"   ├─ min_samples={min_samples}")
	print(f"   ├─ cluster_selection_method={cluster_selection_method}")
	print(f"   └─ metric={metric}")

	hdb = hdbscan.HDBSCAN(
		min_cluster_size=min_cluster_size,
		min_samples=min_samples,
		cluster_selection_method=cluster_selection_method,
		metric=metric,
		core_dist_n_jobs=n_jobs,
	)

	clusterer = hdb.fit(X)
	hdb_labels = clusterer.labels_
	hdb_probs = clusterer.probabilities_
	print(f"[HDBSCAN] labels: {type(hdb_labels)} {hdb_labels.shape} {set(hdb_labels)}")
	print(f"[HDBSCAN] probs: {type(hdb_probs)} {hdb_probs.shape} {set(hdb_probs)}")
	cluster_counts = {int(k): v for k, v in Counter(hdb_labels).items()}
	print(f"[HDBSCAN] {len(np.unique(hdb_labels))} cluster counts:\n{json.dumps(cluster_counts, indent=2, ensure_ascii=False)}")
	num_noise = np.sum(hdb_labels == -1) # outlier
	num_core = len(hdb_labels) - num_noise
	
	print(f"[HDBSCAN] core: {num_core}/{len(all_labels)} ({num_core / len(all_labels):.2%}) | noise: {num_noise}/{len(all_labels)} ({num_noise / len(all_labels):.2%})")
	
	core_indices = np.where(hdb_labels != -1)[0]
	noise_indices = np.where(hdb_labels == -1)[0]
	
	X_core = X[core_indices]
	core_labels = [all_labels[i] for i in core_indices]
	noise_labels = [all_labels[i] for i in noise_indices]
	
	print(f"{len(core_labels)} CORE labels:")
	for _, v in enumerate(sorted(core_labels)):
		print(f"{v}")
	print("-"*140)

	print(f"{len(noise_labels)} NOISE labels:")
	for _, v in enumerate(sorted(noise_labels)):
		print(f"{v}")
	print("-"*140)

	print(f"\n[STEP 4.1] Visualizing HDBSCAN clusters in 2D")
	tsne_projection = TSNE(n_components=2, random_state=0, perplexity=30).fit_transform(X)
	pca_projection = PCA(n_components=2).fit_transform(X)
	print(f"TSNE: {type(tsne_projection)}, {tsne_projection.shape}")
	print(f"PCA: {type(pca_projection)}, {pca_projection.shape}")
	# Determine the number of colors needed for the palette
	# If there are clusters, max_label will be at least 0. If only noise, max_label will be -1.
	max_label = np.max(hdb_labels)
	# The palette size should be at least max_label + 1 to accommodate all cluster indices.
	# We use 12 as a minimum to ensure some variation even with few clusters.
	palette_size = max(max_label + 1, 12)
	color_palette = sns.color_palette('Paired', palette_size)
	cluster_colors = [
		color_palette[x] 
		if x >= 0 else (0.5, 0.5, 0.5)
		for x in hdb_labels
	]
	cluster_member_colors = [
		sns.desaturate(x, p) 
		for x, p in zip(cluster_colors, hdb_probs)
	]

	plt.figure(figsize=(27, 17))
	plt.scatter(*pca_projection.T, s=40, linewidth=1.8, c=cluster_member_colors, alpha=0.8, marker="o")
	plt.title(f"PCA HDBSCAN ({len(np.unique(hdb_labels))} clusters) Noise: {len(noise_labels)} Core: {len(core_labels)}")
	out_cluster_fig_fpath = clusters_fname.replace(".csv", "_pca_hdb_clusters.png")
	plt.savefig(out_cluster_fig_fpath, dpi=150, bbox_inches='tight')
	plt.close()

	plt.figure(figsize=(27, 17))
	plt.scatter(*tsne_projection.T, s=40, linewidth=1.8, c=cluster_member_colors, alpha=0.8, marker="o")
	plt.title(f"TSNE HDBSCAN ({len(np.unique(hdb_labels))} clusters) Noise: {len(noise_labels)} Core: {len(core_labels)}")
	out_cluster_fig_fpath = clusters_fname.replace(".csv", "_tsne_hdb_clusters.png")
	plt.savefig(out_cluster_fig_fpath, dpi=150, bbox_inches='tight')
	plt.close()

	print(f"\n[STEP 5.1] Silhouette analysis for KMeans clustering on {len(core_labels)} semantic cores")
	if nc is None:
		if len(core_labels) > 4000:
			range_n_clusters = range(50, min(3001, len(core_labels) // 10), 50)
		else:
			range_n_clusters = range(10, min(401, len(core_labels) // 2), 5)
		silhouette_scores = []
		print(f"Searching for optimal cluster count {range_n_clusters}...")
		for k in range_n_clusters:
			km = KMeans(n_clusters=k, n_init="auto", random_state=0)
			preds = km.fit_predict(X_core)
			score = silhouette_score(X_core, preds, metric="euclidean", random_state=0)
			silhouette_scores.append(score)
			print(f"\tk: {k:<6} silhouette: {score:.4f}")
		best_k = range_n_clusters[np.argmax(silhouette_scores)]
		print(f"Optimal k selected: {best_k}")
	else:
		best_k = nc
		print(f"Using user-defined k: {best_k}")

	print(f"\n[STEP 5.2] KMeans clustering on {type(X_core)} {X_core.shape} semantic cores with k={best_k}")
	kmeans = KMeans(n_clusters=best_k, n_init="auto", random_state=0)
	core_cluster_ids = kmeans.fit_predict(X_core)


	df_core = pd.DataFrame(
		{
			"label": core_labels,
			"cluster": core_cluster_ids,
		}
	)
	
	print(f"\n[STEP 6] Canonical label induction per cluster on {len(core_labels)} semantic cores")
	cluster_canonicals = {}

	def get_centroid_canonical(cluster_embeddings, cluster_labels):
		# Compute centroid (mean of all embeddings)
		centroid = cluster_embeddings.mean(axis=0, keepdims=True) # (1, embedding_dim)		
		# Find similarity of each label to centroid
		similarities = cosine_similarity(centroid, cluster_embeddings)[0] # (n_samples,)
		# Pick the label with highest similarity
		best_idx = similarities.argmax() # 
		return cluster_labels[best_idx], similarities[best_idx]

	for cid in sorted(df_core.cluster.unique()):
		# Get labels and their embeddings for this cluster
		cluster_mask = df_core.cluster == cid
		cluster_texts = df_core[cluster_mask]["label"].tolist()
		# Get embeddings for this cluster (from X_core)
		cluster_indices = df_core[cluster_mask].index.tolist()
		cluster_embeddings = X_core[cluster_indices]
		# Find centroid-nearest label
		canonical, score = get_centroid_canonical(cluster_embeddings, cluster_texts)
		cluster_canonicals[cid] = {
			"canonical": canonical,
			"score": score,
			"size": len(cluster_texts),
		}
		print(f"\n[Cluster {cid}] contains {len(cluster_texts)} samples:\n{cluster_texts}")
		print(f">> Canonical (centroid-nearest, sim={score:.4f}): {canonical}")
	
	# tfidf = TfidfVectorizer(
	# 	stop_words="english", 
	# 	ngram_range=(1, 3),
	# 	max_features=5,
	# )
	# canonical_threshold = 0.4

	# for cid in sorted(df_core.cluster.unique()):
	# 	cluster_texts = df_core[df_core.cluster == cid]["label"].tolist()
	# 	tfidf_matrix = tfidf.fit_transform(cluster_texts)

	# 	vocab = tfidf.get_feature_names_out()
	# 	scores = tfidf_matrix.mean(axis=0).A1

	# 	ranked = sorted(zip(vocab, scores), key=lambda x: x[1], reverse=True)

	# 	canonical = None
	# 	# Find any term above threshold
	# 	terms_above_threshold = [
	# 		(term, score) for term, score in ranked 
	# 		if score >= canonical_threshold
	# 	]

	# 	if terms_above_threshold:
	# 		# Among terms above threshold, prioritize n-grams
	# 		ngrams_above = [
	# 			(term, score) for term, score in terms_above_threshold 
	# 			if len(term.split()) > 1
	# 		]
			
	# 		if ngrams_above:
	# 			canonical = ngrams_above[0][0]  # Highest scoring n-gram
	# 		else:
	# 			canonical = terms_above_threshold[0][0]  # Highest scoring single word
		
	# 	# No term meets threshold
	# 	# else: canonical remains None

	# 	cluster_canonicals[cid] = {
	# 		"canonical": canonical,
	# 		"size": len(cluster_texts),
	# 		"top_terms": ranked
	# 	}

	# 	print(f"\n[Cluster {cid}] contains {len(cluster_texts)} samples:\n{cluster_texts}")
	# 	print("Top terms:")
	# 	for term, score in ranked:
	# 		print(f"\t- {term:<30}tfidf: {score:<10.7f}{f' >= {canonical_threshold} => POTENTIAL CANONICAL' if score >= canonical_threshold else ''}")
	# 	print(f">> Canonical (threshold >= {canonical_threshold} & n-gram priority): {canonical}")

	print("\n[STEP 7] Saving results")
	df_clusters = pd.DataFrame(
		{
			"label": core_labels + noise_labels,
			"cluster": list(core_cluster_ids) + [-1] * len(noise_labels),
			"canonical_label": ([cluster_canonicals[c]["canonical"] for c in core_cluster_ids] + [None] * len(noise_labels))
		}
	)
	out_csv = clusters_fname.replace(".csv", "_semantic_consolidation.csv")
	df_clusters.to_csv(out_csv, index=False)
	print(f"Saved consolidated labels → {out_csv}")
	print("\n[PIPELINE COMPLETE]")
	print("=" * 120)

	return df_clusters

#### Claude
def evaluate_validation_set(
        model: torch.nn.Module,
        validation_loader: DataLoader,
        criterion: torch.nn.Module,
        device: str,
        topK_values: List[int],
        finetune_strategy: str,
        cache_dir: str,
        chunk_size: int = 1024,
        verbose: bool = True,
        max_in_batch_samples: int = 320  # Limit in-batch computation for speed
) -> Dict:
    """
    Unified validation function to compute in-batch, full-set, and retrieval metrics with proper caching.
    
    This function optimizes validation by:
    1. Using cached embeddings as a starting point
    2. Recomputing needed values for the current model state
    3. Ensuring accuracy by directly computing metrics on a subset for in-batch calculations
    """
    model.eval()
    torch.cuda.empty_cache()
    start_time = time.time()

    # Initialize storage
    all_image_embeds = []
    all_text_embeds = []
    all_labels = []
    in_batch_loss = 0.0
    full_loss = 0.0
    num_batches = len(validation_loader)
    total_samples = len(validation_loader.dataset)
    cosine_similarities = []

    try:
        class_names = validation_loader.dataset.dataset.classes
    except:
        class_names = validation_loader.dataset.unique_labels
    n_classes = len(class_names)

    # Define cache file with unique naming
    cache_file = os.path.join(
            cache_dir,
            f"validation_embeddings_"
            f"{finetune_strategy}_"
            f"bs_{validation_loader.batch_size}_"
            f"{model.__class__.__name__}_"
            f"{re.sub(r'[/@]', '', model.name)}.pt"
    )

    # --- Step 1: Compute small-batch in-batch metrics directly for accuracy ---
    # This gives us accurate in-batch metrics using the current model
    in_batch_metrics = compute_direct_in_batch_metrics(
        model=model,
        validation_loader=validation_loader,
        criterion=criterion,
        device=device,
        topK_values=topK_values,
        max_samples=max_in_batch_samples
    )
    if verbose:
        print(f"Direct in-batch metrics computed in {time.time() - start_time:.1f} sec")

    # --- Step 2: Handle cached embeddings for full-set metrics ---
    cache_start_time = time.time()
    cache_loaded = False
    
    # Load cached embeddings as a starting point if available
    if cache_file and os.path.exists(cache_file):
        if verbose:
            print(f"Loading cached embeddings from {cache_file}")
        try:
            cached = torch.load(cache_file, map_location='cpu')
            all_image_embeds = cached['image_embeds']
            all_text_embeds = cached['text_embeds']
            all_labels = cached['labels']
            class_text_embeds = cached['class_text_embeds']
            cache_loaded = True
            
            if verbose:
                print(f"Cache loaded in {time.time() - cache_start_time:.1f} sec")
        except Exception as e:
            if verbose:
                print(f"Error loading cache: {e}. Will compute from scratch.")
            cache_loaded = False

    # --- Step 3: Process embeddings (either from cache or from scratch) ---
    embed_start_time = time.time()
    
    if cache_loaded:
        # Re-encode all embeddings with current model state
        with torch.no_grad():
            # Recompute class text embeddings with current model
            text_inputs = clip.tokenize(class_names).to(device, non_blocking=True)
            with torch.amp.autocast(device_type=device.type, enabled=True):
                class_text_embeds = model.encode_text(text_inputs)
            class_text_embeds = F.normalize(class_text_embeds, dim=-1).cpu()
            
            # Process validation set in chunks for efficiency
            processed_chunks = 0
            for start_idx in range(0, len(all_labels), chunk_size):
                end_idx = min(start_idx + chunk_size, len(all_labels))
                chunk_size_actual = end_idx - start_idx
                processed_chunks += 1
                
                if verbose and processed_chunks % 5 == 0:
                    print(f"Processing chunk {processed_chunks}... " 
                          f"({start_idx+1}-{end_idx}/{len(all_labels)})")
                
                # We only need to compute full-set similarity
                # No need to recompute all_image_embeds and all_text_embeds
                # Just use them to compute full-set metrics
    else:
        # Compute embeddings and loss from scratch
        with torch.no_grad():
            # Compute class text embeddings
            text_inputs = clip.tokenize(class_names).to(device, non_blocking=True)
            with torch.amp.autocast(device_type=device.type, enabled=True):
                class_text_embeds = model.encode_text(text_inputs)
            class_text_embeds = F.normalize(class_text_embeds, dim=-1).cpu()

            # Single pass through validation set
            for bidx, (images, tokenized_labels, labels_indices) in enumerate(validation_loader):
                batch_size = images.size(0)
                for start in range(0, batch_size, chunk_size):
                    end = min(start + chunk_size, batch_size)
                    chunk_images = images[start:end].to(device, non_blocking=True)
                    chunk_texts = tokenized_labels[start:end].to(device, non_blocking=True)
                    chunk_labels = labels_indices[start:end].to(device, non_blocking=True)
                    chunk_size_actual = end - start

                    with torch.amp.autocast(device_type=device.type, enabled=True):
                        logits_per_image, logits_per_text = model(chunk_images, chunk_texts)
                        image_embeds = model.encode_image(chunk_images)
                        text_embeds = model.encode_text(chunk_texts)

                    # In-batch loss calculation (not used for metrics, but included for cache)
                    ground_truth = torch.arange(chunk_size_actual, device=device)
                    loss_img = criterion(logits_per_image, ground_truth)
                    loss_txt = criterion(logits_per_text, ground_truth)
                    batch_loss = 0.5 * (loss_img.item() + loss_txt.item())
                    full_loss += batch_loss * (chunk_size_actual / batch_size)

                    # Normalize and store embeddings
                    image_embeds = F.normalize(image_embeds, dim=-1).cpu()
                    text_embeds = F.normalize(text_embeds, dim=-1).cpu()
                    all_image_embeds.append(image_embeds)
                    all_text_embeds.append(text_embeds)
                    all_labels.extend(chunk_labels.cpu().tolist())

                # Print progress
                if verbose and ((bidx + 1) % 10 == 0 or bidx + 1 == num_batches):
                    print(f"Processed {bidx + 1}/{num_batches} batches")

            # Concatenate embeddings
            all_image_embeds = torch.cat(all_image_embeds, dim=0)
            all_text_embeds = torch.cat(all_text_embeds, dim=0)
            all_labels = torch.tensor(all_labels)

            # Save embeddings to cache
            os.makedirs(os.path.dirname(cache_file), exist_ok=True)
            cache_content = {
                'image_embeds': all_image_embeds,
                'text_embeds': all_text_embeds,
                'labels': all_labels,
                'class_text_embeds': class_text_embeds,
            }
            torch.save(cache_content, cache_file)
            if verbose:
                print(f"Saved embeddings to {cache_file}")

    if verbose:
        print(f"Embeddings processed in {time.time() - embed_start_time:.1f} sec")

    # --- Step 4: Compute full-set metrics with current model state ---
    metrics_start_time = time.time()
    
    # Convert to device for computation
    device_image_embeds = all_image_embeds.to(device)
    device_class_text_embeds = class_text_embeds.to(device)
    device_labels = all_labels.to(device) if isinstance(all_labels, torch.Tensor) else torch.tensor(all_labels, device=device)
    
    # Compute similarity matrix using current embeddings
    similarity_i2t = device_image_embeds @ device_class_text_embeds.T
    
    # Image-to-Text accuracy (full-set)
    img2txt_preds = similarity_i2t.argmax(dim=1)
    img2txt_acc = (img2txt_preds == device_labels).float().mean().item()
    
    # Image-to-Text top-K accuracy (full-set)
    img2txt_topk_acc = {}
    valid_k_values = [k for k in topK_values if k <= n_classes]
    
    for k in valid_k_values:
        topk_indices = similarity_i2t.topk(k, dim=1)[1]
        correct = (topk_indices == device_labels.unsqueeze(1)).any(dim=1)
        img2txt_topk_acc[k] = correct.float().mean().item()
    
    # Text-to-Image metrics (using class embeddings)
    similarity_t2i = device_class_text_embeds @ device_image_embeds.T
    txt2img_topk_acc = {}
    
    for k in topK_values:
        class_correct = 0
        effective_k = min(k, len(device_image_embeds))
        
        topk_indices = similarity_t2i.topk(effective_k, dim=1)[1].cpu()
        for class_idx in range(n_classes):
            retrieved_labels = all_labels[topk_indices[class_idx]]
            if class_idx in retrieved_labels:
                class_correct += 1
        
        txt2img_topk_acc[k] = class_correct / n_classes
    
    txt2img_acc = txt2img_topk_acc.get(1, 0.0)
    
    # Image-to-Text MRR
    ranks = similarity_i2t.argsort(dim=1, descending=True)
    rr_indices = ranks.eq(device_labels.view(-1, 1)).nonzero(as_tuple=True)[1] + 1
    img2txt_mrr = (1.0 / rr_indices.float()).mean().item()
    
    # Package full-set metrics
    full_metrics = {
        "val_loss": float(in_batch_metrics["val_loss"]),  # Use the more accurate loss from direct computation
        "img2txt_acc": float(img2txt_acc),
        "txt2img_acc": float(txt2img_acc),
        "img2txt_topk_acc": {str(k): float(v) for k, v in img2txt_topk_acc.items()},
        "txt2img_topk_acc": {str(k): float(v) for k, v in txt2img_topk_acc.items()},
        "mean_reciprocal_rank": float(img2txt_mrr),
        "cosine_similarity": float(in_batch_metrics["cosine_similarity"])  # Use direct computation result
    }
    
    if verbose:
        print(f"Full-set metrics computed in {time.time() - metrics_start_time:.1f} sec")

    # --- Step 5: Compute retrieval metrics ---
    retrieval_start_time = time.time()
    
    # Reuse the similarity matrices we just computed
    img2txt_metrics = compute_retrieval_metrics_from_similarity(
        similarity_matrix=similarity_i2t,
        query_labels=device_labels,
        candidate_labels=torch.arange(n_classes, device=device),
        topK_values=topK_values,
        mode="Image-to-Text",
        max_k=n_classes
    )
    
    # Get class counts for text-to-image retrieval
    class_counts = torch.bincount(device_labels, minlength=n_classes)
    
    txt2img_metrics = compute_retrieval_metrics_from_similarity(
        similarity_matrix=similarity_t2i,
        query_labels=torch.arange(n_classes, device=device),
        candidate_labels=device_labels,
        topK_values=topK_values,
        mode="Text-to-Image",
        class_counts=class_counts
    )
    
    if verbose:
        print(f"Retrieval metrics computed in {time.time() - retrieval_start_time:.1f} sec")

    # --- Step 6: Report and return results ---
    if verbose:
        print("\n--- Validation Metrics ---")
        print("In-batch Metrics:")
        print(json.dumps(in_batch_metrics, indent=2, ensure_ascii=False))
        print("Full-set Metrics:")
        print(json.dumps(full_metrics, indent=2, ensure_ascii=False))
        print("Image-to-Text Retrieval:")
        print(json.dumps(img2txt_metrics, indent=2, ensure_ascii=False))
        print("Text-to-Image Retrieval:")
        print(json.dumps(txt2img_metrics, indent=2, ensure_ascii=False))
        print(f"Validation evaluation completed in {time.time() - start_time:.1f} sec")

    return {
        "in_batch_metrics": in_batch_metrics,
        "full_metrics": full_metrics,
        "img2txt_metrics": img2txt_metrics,
        "txt2img_metrics": txt2img_metrics
    }

def compute_direct_in_batch_metrics(
        model: torch.nn.Module,
        validation_loader: DataLoader,
        criterion: torch.nn.Module,
        device: str,
        topK_values: List[int],
        max_samples: int = 320  # Limit to this many samples for speed
) -> Dict:
    """
    Compute in-batch metrics directly using the current model state.
    This is more accurate than using cached embeddings but limited to a subset
    of validation data for efficiency.
    """
    model.eval()
    total_loss = 0.0
    total_img2txt_correct = 0
    total_txt2img_correct = 0
    processed_batches = 0
    total_samples = 0
    cosine_similarities = []
    
    try:
        class_names = validation_loader.dataset.dataset.classes
    except:
        class_names = validation_loader.dataset.unique_labels
    
    n_classes = len(class_names)
    valid_k_values = [k for k in topK_values if k <= n_classes]
    
    img2txt_topk_accuracy = {k: 0 for k in valid_k_values}
    txt2img_topk_accuracy = {k: 0 for k in topK_values}
    
    with torch.no_grad():
        for bidx, (images, tokenized_labels, labels_indices) in enumerate(validation_loader):
            # Stop processing if we've reached max_samples
            if total_samples >= max_samples:
                break
                
            batch_size = images.size(0)
            # Adjust batch size if adding the whole batch would exceed max_samples
            if total_samples + batch_size > max_samples:
                effective_batch_size = max_samples - total_samples
                images = images[:effective_batch_size]
                tokenized_labels = tokenized_labels[:effective_batch_size]
                labels_indices = labels_indices[:effective_batch_size]
                batch_size = effective_batch_size
            
            images = images.to(device, non_blocking=True)
            tokenized_labels = tokenized_labels.to(device, non_blocking=True)
            
            with torch.amp.autocast(device_type=device.type, enabled=True):
                logits_per_image, logits_per_text = model(images, tokenized_labels)
                
                # Ground truth for contrastive loss: diagonal of the similarity matrix
                ground_truth = torch.arange(batch_size, device=device)
                
                # Compute loss
                loss_img = criterion(logits_per_image, ground_truth)
                loss_txt = criterion(logits_per_text, ground_truth)
                batch_loss = 0.5 * (loss_img.item() + loss_txt.item())
                total_loss += batch_loss
            
            # Top-1 image-to-text accuracy
            img2txt_preds = torch.argmax(logits_per_image, dim=1)
            img2txt_correct = (img2txt_preds == ground_truth).sum().item()
            total_img2txt_correct += img2txt_correct
            
            # Top-1 text-to-image accuracy
            txt2img_preds = torch.argmax(logits_per_text, dim=1)
            txt2img_correct = (txt2img_preds == ground_truth).sum().item()
            total_txt2img_correct += txt2img_correct
            
            # Top-K accuracy for image-to-text
            for k in valid_k_values:
                topk_preds = torch.topk(logits_per_image, k=min(k, batch_size), dim=1)[1]
                topk_correct = sum([(ground_truth[i] in topk_preds[i]) for i in range(batch_size)])
                img2txt_topk_accuracy[k] += topk_correct
            
            # Top-K accuracy for text-to-image
            for k in topK_values:
                topk_preds = torch.topk(logits_per_text, k=min(k, batch_size), dim=1)[1]
                topk_correct = sum([(ground_truth[i] in topk_preds[i]) for i in range(batch_size)])
                txt2img_topk_accuracy[k] += topk_correct
            
            # Compute cosine similarity between corresponding image and text embeddings
            with torch.amp.autocast(device_type=device.type, enabled=True):
                image_embeds = model.encode_image(images)
                text_embeds = model.encode_text(tokenized_labels)
            
            # Normalize embeddings
            image_embeds = F.normalize(image_embeds, dim=-1)
            text_embeds = F.normalize(text_embeds, dim=-1)
            
            # Calculate cosine similarity for each image-text pair
            for i in range(batch_size):
                cos_sim = F.cosine_similarity(image_embeds[i:i+1], text_embeds[i:i+1], dim=-1).item()
                cosine_similarities.append(cos_sim)
            
            processed_batches += 1
            total_samples += batch_size
    
    # Calculate final metrics
    if total_samples == 0:
        return {
            "val_loss": 0.0,
            "img2txt_acc": 0.0,
            "txt2img_acc": 0.0,
            "img2txt_topk_acc": {str(k): 0.0 for k in valid_k_values},
            "txt2img_topk_acc": {str(k): 0.0 for k in topK_values},
            "cosine_similarity": 0.0
        }
    
    avg_loss = total_loss / processed_batches
    img2txt_acc = total_img2txt_correct / total_samples
    txt2img_acc = total_txt2img_correct / total_samples
    
    img2txt_topk_acc = {k: v / total_samples for k, v in img2txt_topk_accuracy.items()}
    txt2img_topk_acc = {k: v / total_samples for k, v in txt2img_topk_accuracy.items()}
    
    avg_cos_sim = sum(cosine_similarities) / len(cosine_similarities) if cosine_similarities else 0.0
    
    return {
        "val_loss": float(avg_loss),
        "img2txt_acc": float(img2txt_acc),
        "txt2img_acc": float(txt2img_acc),
        "img2txt_topk_acc": {str(k): float(v) for k, v in img2txt_topk_acc.items()},
        "txt2img_topk_acc": {str(k): float(v) for k, v in txt2img_topk_acc.items()},
        "cosine_similarity": float(avg_cos_sim)
    }

def compute_retrieval_metrics_from_similarity(
        similarity_matrix: torch.Tensor,
        query_labels: torch.Tensor,
        candidate_labels: torch.Tensor,
        topK_values: List[int],
        mode: str = "Image-to-Text",
        class_counts: torch.Tensor = None,
        max_k: int = None
) -> Dict:
    """
    Compute retrieval metrics (mP@K, mAP@K, Recall@K) using pre-computed similarity matrix.
    This is a streamlined version of get_retrieval_metrics that focuses on performance.
    """
    num_queries, num_candidates = similarity_matrix.shape
    
    # Filter K values if max_k is specified
    if max_k is not None:
        valid_K_values = [K for K in topK_values if K <= max_k]
    else:
        valid_K_values = topK_values
    
    metrics = {
        "mP": {},
        "mAP": {},
        "Recall": {},
    }
    
    # Sort once for all K values to improve efficiency
    all_sorted_indices = torch.argsort(-similarity_matrix, dim=1)
    
    for K in valid_K_values:
        top_k_indices = all_sorted_indices[:, :K]
        
        precision, recall, ap = [], [], []
        for i in range(num_queries):
            true_label = query_labels[i]
            retrieved_labels = candidate_labels[top_k_indices[i]]
            
            # Count correct items in top-K 
            correct_mask = (retrieved_labels == true_label)
            correct = correct_mask.sum().item()
            
            # 1. Precision @ K
            precision.append(correct / K)
            
            # 2. Compute Recall@K
            if mode == "Image-to-Text":
                relevant_count = 1  # Single relevant item per query
            else:
                relevant_count = (
                    class_counts[true_label].item()
                    if class_counts is not None
                    else 0
                )
            
            if relevant_count > 0:
                recall.append(correct / relevant_count)
            else:
                recall.append(0.0)
            
            # 3. Compute AP@K
            relevant_positions = torch.where(correct_mask)[0]
            p_at = []
            cumulative_correct = 0
            
            for pos in relevant_positions:
                if pos < K:  # Only consider positions within top-K
                    cumulative_correct += 1
                    precision_at_rank = cumulative_correct / (pos + 1)
                    p_at.append(precision_at_rank)
            
            # Determine normalization factor for AP
            if mode == "Image-to-Text":
                R = 1  # Always 1 relevant item for image-to-text
            else:
                R = (
                    class_counts[true_label].item()
                    if class_counts is not None
                    else 0
                )
            
            # Handle edge cases
            if R == 0 or len(p_at) == 0:
                ap.append(0.0)
            else:
                ap.append(sum(p_at) / min(R, K))
        
        # Store metrics for this K
        metrics["mP"][str(K)] = torch.tensor(precision).mean().item()
        metrics["mAP"][str(K)] = torch.tensor(ap).mean().item()
        metrics["Recall"][str(K)] = torch.tensor(recall).mean().item()
    
    return metrics

def plot_comparison_metrics_split(
		dataset_name: str,
		pretrained_img2txt_dict: dict,
		pretrained_txt2img_dict: dict,
		finetuned_img2txt_dict: dict,
		finetuned_txt2img_dict: dict,
		model_name: str,
		finetune_strategy: str,
		results_dir: str,
		topK_values: list,
		figure_size=(7, 7),
		DPI: int = 300,
	):
	metrics = ["mP", "mAP", "Recall"]
	modes = ["Image-to-Text", "Text-to-Image"]
	all_model_architectures = [
		'RN50', 
		'RN101', 
		'RN50x4', 
		'RN50x16', 
		'RN50x64', 
		'ViT-B/32', 
		'ViT-B/16', 
		'ViT-L/14', 
		'ViT-L/14@336px',
	]

	if model_name not in finetuned_img2txt_dict.keys():
		print(f"WARNING: {model_name} not found in finetuned_img2txt_dict. Skipping...")
		print(json.dumps(finetuned_img2txt_dict, indent=4, ensure_ascii=False))
		return
	if model_name not in finetuned_txt2img_dict.keys():
		print(f"WARNING: {model_name} not found in finetuned_txt2img_dict. Skipping...")
		print(json.dumps(finetuned_txt2img_dict, indent=4, ensure_ascii=False))
		return
	model_name_idx = all_model_architectures.index(model_name) if model_name in all_model_architectures else 0
	model_colors = plt.cm.tab10.colors

	for mode in modes:
		pretrained_dict = pretrained_img2txt_dict if mode == "Image-to-Text" else pretrained_txt2img_dict
		finetuned_dict = finetuned_img2txt_dict if mode == "Image-to-Text" else finetuned_txt2img_dict
		print(f"\n{'='*80}")
		print(f"ANALYSIS: {mode} | Model: {model_name} | Finetune: {finetune_strategy}")
		print(f"{'='*80}")
		for metric in metrics:
			print(f"\nMetric: {metric}")
			fig, ax = plt.subplots(figsize=figure_size)
			fname = f"{dataset_name}_{finetune_strategy}_finetune_vs_pretrained_CLIP_{re.sub(r'[/@]', '-', model_name)}_{mode.replace('-', '_')}_{metric}_comparison.png"
			file_path = os.path.join(results_dir, fname)
			
			# Fix: Check if metric exists in both dictionaries with proper nesting
			if metric not in pretrained_dict.get(model_name, {}):
				print(f"WARNING: Metric {metric} not found in pretrained_{mode.lower().replace('-', '_')}_dict for {model_name}")
				continue
				
			if finetune_strategy not in finetuned_dict.get(model_name, {}) or metric not in finetuned_dict.get(model_name, {}).get(finetune_strategy, {}):
				print(f"WARNING: Metric {metric} not found in finetuned_{mode.lower().replace('-', '_')}_dict for {model_name}/{finetune_strategy}")
				continue
			
			# Get available k values that exist in both dictionaries
			k_values = sorted(
				k for k in topK_values if
				str(k) in pretrained_dict.get(model_name, {}).get(metric, {}) and
				str(k) in finetuned_dict.get(model_name, {}).get(finetune_strategy, {}).get(metric, {})
			)
			
			if not k_values:
				print(f"WARNING: No matching K values found for {metric}")
				continue
				
			pretrained_vals = [pretrained_dict[model_name][metric].get(str(k), float('nan')) for k in k_values]
			finetuned_vals = [finetuned_dict[model_name][finetune_strategy][metric].get(str(k), float('nan')) for k in k_values]
			
			# Plot Pre-trained
			ax.plot(
				k_values,
				pretrained_vals,
				label=f"Pre-trained CLIP {model_name}",
				color=model_colors[model_name_idx],
				linestyle='--',
				marker='o',
				linewidth=2,
				alpha=0.7
			)
			# Plot Fine-tuned
			ax.plot(
				k_values,
				finetuned_vals,
				label=f"{finetune_strategy.capitalize()} Fine-tune",
				color=model_colors[model_name_idx],
				linestyle='-',
				marker='s',
				linewidth=2
			)
			# Add annotation for key Ks
			for k in [1, 10, 20]:
				if k in k_values:
					pre = pretrained_dict[model_name][metric][str(k)]
					fine = finetuned_dict[model_name][finetune_strategy][metric][str(k)]
					imp = (fine - pre) / pre * 100 if pre != 0 else 0
					color = 'darkgreen' if imp >= 0 else 'red'
					ax.annotate(
						f"{imp:+.1f}%",
						xy=(k, fine),
						xytext=(5, 5),
						textcoords='offset points',
						fontsize=9,
						fontweight='bold',
						color=color,
						bbox=dict(facecolor='white', edgecolor='none', alpha=0.7, pad=0.3)
					)
			# Axes formatting
			ax.set_title(f"{mode}: {metric}@K", fontsize=12, fontweight='bold')
			ax.set_xlabel("K", fontsize=11)
			ax.set_xticks(k_values)
			ax.grid(True, linestyle='--', alpha=0.9)
			ax.set_ylim(bottom=-0.01, top=1.01)
			ax.legend(fontsize=9, loc='best')
			# Save and close
			plt.tight_layout()
			plt.savefig(file_path, dpi=DPI, bbox_inches='tight')
			plt.close(fig)
			print(f"Saved: {file_path}")

def plot_comparison_metrics_merged(
		dataset_name: str,
		pretrained_img2txt_dict: dict,
		pretrained_txt2img_dict: dict,
		finetuned_img2txt_dict: dict,
		finetuned_txt2img_dict: dict,
		model_name: str,  # e.g., 'ViT-B/32'
		finetune_strategy: str,  # e.g., 'full'
		results_dir: str,
		topK_values: list,
		figure_size=(14, 5),
		DPI: int = 300,
	):
	metrics = ["mP", "mAP", "Recall"]
	modes = ["Image-to-Text", "Text-to-Image"]
	all_model_architectures = ['RN50', 'RN101', 'RN50x4', 'RN50x16', 'RN50x64', 'ViT-B/32', 'ViT-B/16', 'ViT-L/14', 'ViT-L/14@336px']
	# Validate model_name and finetune_strategy
	if model_name not in finetuned_img2txt_dict or finetune_strategy not in finetuned_img2txt_dict.get(model_name, {}):
			print(f"WARNING: {finetune_strategy} for {model_name} not found in finetuned_img2txt_dict. Skipping...")
			return
	if model_name not in finetuned_txt2img_dict or finetune_strategy not in finetuned_txt2img_dict.get(model_name, {}):
			print(f"WARNING: {finetune_strategy} for {model_name} not found in finetuned_txt2img_dict. Skipping...")
			return
	model_name_idx = all_model_architectures.index(model_name) if model_name in all_model_architectures else 0
	model_colors = plt.cm.tab10.colors
	# Print detailed analysis information to logs
	print(f"\n{'='*80}")
	print(f"DETAILED PERFORMANCE ANALYSIS FOR {dataset_name} - {model_name} WITH {finetune_strategy.capitalize()} FINE-TUNING")
	print(f"{'='*80}")
	# Create separate figures for each mode
	for i, mode in enumerate(modes):
			fig, axes = plt.subplots(1, 3, figsize=figure_size, constrained_layout=True)
			fname = f"{dataset_name}_{finetune_strategy}_finetune_vs_pretrained_CLIP_{re.sub(r'[/@]', '-', model_name)}_retrieval_performance_comparison_{mode.replace('-', '_')}_merged.png"
			file_path = os.path.join(results_dir, fname)
			fig.suptitle(
					f'$\\it{{{mode}}}$ Retrieval Performance Comparison\n'
					f'Pre-trained CLIP {model_name} vs. {finetune_strategy.capitalize()} Fine-tuning',
					fontsize=12,
					fontweight='bold',
			)
			# Select the appropriate dictionaries
			pretrained_dict = pretrained_img2txt_dict if mode == "Image-to-Text" else pretrained_txt2img_dict
			finetuned_dict = finetuned_img2txt_dict if mode == "Image-to-Text" else finetuned_txt2img_dict
			print(f"\n{'-'*40}")
			print(f"MODE: {mode}: {fname}")
			print(f"{'-'*40}")
			for j, metric in enumerate(metrics):
					ax = axes[j]
					print(f"\nMetric: {metric}")
					print("-" * 20)
					# Compute aligned k_values across both dictionaries
					k_values = sorted(
							k for k in topK_values if
							str(k) in pretrained_dict.get(model_name, {}).get(metric, {}) and
							str(k) in finetuned_dict.get(model_name, {}).get(finetune_strategy, {}).get(metric, {})
					)
					if not k_values:
							print(f"WARNING: No matching K values for {mode}, {metric}")
							continue
					# Extract values safely with .get()
					pretrained_values = [pretrained_dict.get(model_name, {}).get(metric, {}).get(str(k), float('nan')) for k in k_values]
					finetuned_values = [finetuned_dict.get(model_name, {}).get(finetune_strategy, {}).get(metric, {}).get(str(k), float('nan')) for k in k_values]
					# Plot pre-trained model performance
					ax.plot(
							k_values,
							pretrained_values,
							label=f"Pre-trained CLIP {model_name}",
							color=model_colors[model_name_idx],
							marker='o',
							linestyle='--',
							linewidth=2,
							markersize=5,
							alpha=0.7,
					)
					# Plot fine-tuned model performance
					ax.plot(
							k_values,
							finetuned_values,
							label=f"{finetune_strategy.capitalize()} Fine-tune",
							color=model_colors[model_name_idx],
							marker='s',
							linestyle='-',
							linewidth=2,
							markersize=5,
					)
					# Add improvement percentages at key points
					key_k_values = [1, 10, 20]  # Annotate these K values if available
					for k in key_k_values:
							if k in k_values:
									k_idx = k_values.index(k)
									pretrained_val = pretrained_values[k_idx]
									finetuned_val = finetuned_values[k_idx]
									if pretrained_val != 0:  # Avoid division by zero
											improvement = ((finetuned_val - pretrained_val) / pretrained_val) * 100
											text_color = 'darkgreen' if improvement >= 0 else 'red'
											ax.annotate(
													f"{'+' if improvement >= 0 else ''}{improvement:.1f}%",
													xy=(k, finetuned_val),
													xytext=(5, 5),
													textcoords='offset points',
													fontsize=8.5,
													fontweight='bold',
													color=text_color,
													bbox=dict(facecolor='white', edgecolor='none', alpha=0.7, pad=0.3),
											)
					# Axes formatting
					ax.set_xlabel('K', fontsize=11)
					ax.set_title(f'{metric}@K', fontsize=10, fontweight='bold')
					ax.grid(True, linestyle='--', alpha=0.9)
					ax.set_xticks(k_values)
					ax.set_ylim(-0.01, 1.01)  # Fixed range for consistency
					if j == 0:  # Add legend to first subplot only
							ax.legend(fontsize=9, loc='best')
					# Print detailed metrics to logs (optional, retained from original)
					if pretrained_values and finetuned_values:
							print(f"K-specific performance:")
							print(f"{'K':<5} {'Pre-trained':<12} {'Fine-tuned':<12} {'Improvement':<12}")
							for k, pre, fine in zip(k_values, pretrained_values, finetuned_values):
									imp = ((fine - pre) / pre * 100) if pre != 0 else 0
									print(f"{k:<5} {pre:.4f}{' ':<10} {fine:.4f}{' ':<10} {imp:+.2f}%")
							avg_improvement = sum(((fine - pre) / pre * 100 if pre != 0 else 0) for pre, fine in zip(pretrained_values, finetuned_values)) / len(k_values)
							print(f"\nAverage improvement: {avg_improvement:+.2f}%")
			# Save the figure for this mode
			plt.savefig(file_path, dpi=DPI, bbox_inches='tight')
			print(f"Saved: {file_path}")
			plt.close(fig)
	# Print overall summary (simplified, retained from original)
	print(f"\n{'='*40}")
	print(f"OVERALL PERFORMANCE SUMMARY")
	print(f"{'='*40}")
	for mode in modes:
			pretrained_dict = pretrained_img2txt_dict if mode == "Image-to-Text" else pretrained_txt2img_dict
			finetuned_dict = finetuned_img2txt_dict if mode == "Image-to-Text" else finetuned_txt2img_dict
			print(f"\nMode: {mode}")
			for metric in metrics:
					k_values = sorted(
							k for k in topK_values if
							str(k) in pretrained_dict.get(model_name, {}).get(metric, {}) and
							str(k) in finetuned_dict.get(model_name, {}).get(finetune_strategy, {}).get(metric, {})
					)
					if k_values:
							improvements = [
									((finetuned_dict[model_name][finetune_strategy][metric][str(k)] - pretrained_dict[model_name][metric][str(k)]) /
									 pretrained_dict[model_name][metric][str(k)] * 100)
									for k in k_values if pretrained_dict[model_name][metric][str(k)] != 0
							]
							if improvements:
									avg_improvement = sum(improvements) / len(improvements)
									print(f"  {metric}: Average improvement across all K values: {avg_improvement:+.2f}%")
	print(f"\n{'='*80}")

def plot_comparison_metrics_merged_orig(
		dataset_name: str,
		pretrained_img2txt_dict: dict,
		pretrained_txt2img_dict: dict,
		finetuned_img2txt_dict: dict,
		finetuned_txt2img_dict: dict,
		model_name: str,  # e.g., 'ViT-B/32'
		finetune_strategy: str,  # e.g., 'LoRA'
		results_dir: str,
		topK_values: list,
		figure_size=(14, 5),
		DPI: int=300,
	):
	metrics = ["mP", "mAP", "Recall"]
	modes = ["Image-to-Text", "Text-to-Image"]
	all_model_architectures = ['RN50', 'RN101', 'RN50x4', 'RN50x16', 'RN50x64', 'ViT-B/32', 'ViT-B/16', 'ViT-L/14', 'ViT-L/14@336px']
	print(f"pretrained_img2txt_dict:")
	print(json.dumps(pretrained_img2txt_dict, indent=4, ensure_ascii=False))
	print(f"pretrained_txt2img_dict:")
	print(json.dumps(pretrained_txt2img_dict, indent=4, ensure_ascii=False))
	print()

	print(f"finetuned_img2txt_dict:")
	print(json.dumps(finetuned_img2txt_dict, indent=4, ensure_ascii=False))
	print(f"finetuned_txt2img_dict:")
	print(json.dumps(finetuned_txt2img_dict, indent=4, ensure_ascii=False))
	
	if model_name not in finetuned_img2txt_dict or finetune_strategy not in finetuned_img2txt_dict[model_name]:
		print(f"WARNING: {finetune_strategy} for {model_name} not found in finetuned_img2txt_dict. Skipping...")
		return
	if model_name not in finetuned_txt2img_dict or finetune_strategy not in finetuned_txt2img_dict[model_name]:
		print(f"WARNING: {finetune_strategy} for {model_name} not found in finetuned_txt2img_dict. Skipping...")
		return

	model_name_idx = all_model_architectures.index(model_name) if model_name in all_model_architectures else 0
	model_colors = plt.cm.tab10.colors
	
	# Print detailed analysis information to logs
	print(f"\n{'='*80}")
	print(f"DETAILED PERFORMANCE ANALYSIS FOR {dataset_name} - {model_name} WITH {finetune_strategy.capitalize()} FINE-TUNING")
	print(f"{'='*80}")
	
	# Create separate figures for each mode
	for i, mode in enumerate(modes):
		# Create a new figure for each mode
		fig, axes = plt.subplots(1, 3, figsize=figure_size, constrained_layout=True)
		fname = f"{dataset_name}_{finetune_strategy}_finetune_vs_pretrained_CLIP_{re.sub(r'[/@]', '-', model_name)}_retrieval_performance_comparison_{mode.replace('-', '_')}_merged.png"
		# Set a descriptive title for the figure
		file_path = os.path.join(results_dir, fname)
		fig.suptitle(
			f'$\\it{{{mode}}}$ Retrieval Performance Comparison\n'
			f'Pre-trained CLIP {model_name} vs. {finetune_strategy.capitalize()} Fine-tuning',
			fontsize=12,
			fontweight='bold',
		)
		
		# Select the appropriate dictionaries
		pretrained_dict = pretrained_img2txt_dict if mode == "Image-to-Text" else pretrained_txt2img_dict
		finetuned_dict = finetuned_img2txt_dict if mode == "Image-to-Text" else finetuned_txt2img_dict
		
		print(f"\n{'-'*40}")
		print(f"MODE: {mode}: {fname}")
		print(f"{'-'*40}")
		
		for j, metric in enumerate(metrics):
			ax = axes[j]
			
			print(f"\nMetric: {metric}")
			print("-" * 20)
			
			# Lists to store values for logging
			k_values = []
			pretrained_values = []
			finetuned_values = []
			improvement_percentages = []
			
			# Plot pre-trained model performance
			if model_name in pretrained_dict and metric in pretrained_dict[model_name]:
				k_values = sorted([int(k) for k in pretrained_dict[model_name][metric].keys() if int(k) in topK_values])
				values = [pretrained_dict[model_name][metric][str(k)] for k in k_values]
				pretrained_values = values
				
				pretrained_line, = ax.plot(
					k_values,
					values,
					label=f"Pre-trained CLIP {model_name}",
					color=model_colors[model_name_idx],
					marker='o',
					linestyle='--',
					linewidth=2,
					markersize=5,
					alpha=0.7,
				)
			
			# Plot fine-tuned model performance
			if (
				model_name in finetuned_dict and 
				metric in finetuned_dict[model_name][finetune_strategy] and
				finetune_strategy in finetuned_dict[model_name]
			):
				k_values = sorted([int(k) for k in finetuned_dict[model_name][finetune_strategy][metric].keys() if int(k) in topK_values])
				values = [finetuned_dict[model_name][finetune_strategy][metric][str(k)] for k in k_values]
				finetuned_values = values
				
				finetuned_line, = ax.plot(
					k_values,
					values,
					label=f"{finetune_strategy.capitalize()} Fine-tune",
					color=model_colors[model_name_idx],
					marker='s',
					linestyle='-',
					linewidth=2,
					markersize=5
				)
				
				# Add improvement percentages at key points
				if model_name in pretrained_dict:
					key_k_values = [1, 10, 20]  # Annotate these K values if available
					for k in key_k_values:
						if k in k_values:
							k_idx = k_values.index(k)
							pretrained_val = pretrained_dict[model_name][metric][str(k)]
							finetuned_val = values[k_idx]
							improvement = ((finetuned_val - pretrained_val) / pretrained_val) * 100
							
							# Set color based on improvement value
							text_color = 'darkgreen' if improvement >= 0 else 'red'
							
							# Place annotations to the right with slight upward offset
							ax.annotate(
								f"{'+' if improvement >= 0 else ''}{improvement:.1f}%",
								xy=(k, finetuned_val),
								xytext=(5, 5),  # Fixed offset to the right and slightly up
								textcoords='offset points',
								fontsize=8.5,
								fontweight='bold',
								color=text_color,  # Apply the color
								bbox=dict(
									facecolor='white',
									edgecolor='none',
									alpha=0.7,
									pad=0.3
								)
							)
			
			ax.set_xlabel('K', fontsize=11)
			# ax.set_ylabel(f'{metric}@K', fontsize=11)
			ax.set_title(f'{metric}@K', fontsize=10, fontweight='bold')
			ax.grid(True, linestyle='--', alpha=0.9)
			ax.set_xticks(topK_values)
			
			# Set y-axis limits based on data
			all_values = []
			if model_name in pretrained_dict and metric in pretrained_dict[model_name]:
				all_values.extend([pretrained_dict[model_name][metric][str(k)] for k in k_values if str(k) in pretrained_dict[model_name][metric]])
			if model_name in finetuned_dict and metric in finetuned_dict[model_name] and finetune_strategy in finetuned_dict[model_name]:
				all_values.extend([finetuned_dict[model_name][metric][str(k)] for k in k_values if str(k) in finetuned_dict[model_name][metric]])
			
			if all_values:
				min_val = min(all_values)
				max_val = max(all_values)
				padding = 0.1 * (max_val - min_val) if max_val > min_val else 0.1
				# ax.set_ylim(bottom=max(0, min_val - padding), top=min(1.0, max_val + padding))
				ax.set_ylim(bottom=-0.01, top=1.01)
			
			# Add legend to first subplot only
			if j == 0:
					ax.legend(fontsize=9, loc='best')
					
			# Print detailed metrics to logs
			if improvement_percentages:
					# Print K-specific improvements
					print(f"K-specific performance:")
					print(f"{'K':<5} {'Pre-trained':<12} {'Fine-tuned':<12} {'Improvement':<12}")
					for k, imp, pre, fine in improvement_percentages:
							print(f"{k:<5} {pre:.4f}{' ':<10} {fine:.4f}{' ':<10} {imp:+.2f}%")
					
					# Print summary statistics
					avg_improvement = sum([imp for _, imp, _, _ in improvement_percentages]) / len(improvement_percentages)
					max_improvement_data = max(improvement_percentages, key=lambda x: x[1])
					min_improvement_data = min(improvement_percentages, key=lambda x: x[1])
					
					print("\nSummary statistics:")
					print(f"Average improvement: {avg_improvement:+.2f}%")
					print(f"Maximum improvement: {max_improvement_data[1]:+.2f}% at K={max_improvement_data[0]}")
					print(f"Minimum improvement: {min_improvement_data[1]:+.2f}% at K={min_improvement_data[0]}")
					
					# Calculate Area Under the Curve improvement if applicable
					if len(pretrained_values) == len(finetuned_values) and len(pretrained_values) > 1:
							pre_auc = sum(pretrained_values)
							fine_auc = sum(finetuned_values)
							auc_improvement = ((fine_auc - pre_auc) / pre_auc) * 100
							print(f"Area Under Curve improvement: {auc_improvement:+.2f}%")
		
		# Save the figure for this mode
		plt.savefig(
			fname=file_path,
			dpi=DPI,
			bbox_inches='tight',
		)
		plt.close(fig)
	
	# Print overall summary
	print(f"\n{'='*40}")
	print(f"OVERALL PERFORMANCE SUMMARY")
	print(f"{'='*40}")
	
	for mode in modes:
		pretrained_dict = pretrained_img2txt_dict if mode == "Image-to-Text" else pretrained_txt2img_dict
		finetuned_dict = finetuned_img2txt_dict if mode == "Image-to-Text" else finetuned_txt2img_dict
		
		print(f"\nMode: {mode}")
		for metric in metrics:
			if (model_name in pretrained_dict and metric in pretrained_dict[model_name] and
				model_name in finetuned_dict and metric in finetuned_dict[model_name]):
				
				# Calculate average improvement across all K values
				k_values = sorted([int(k) for k in pretrained_dict[model_name][metric].keys() if int(k) in topK_values])
				improvements = []
				
				for k in k_values:
					str_k = str(k)
					if str_k in pretrained_dict[model_name][metric] and str_k in finetuned_dict[model_name][metric]:
						pretrained_val = pretrained_dict[model_name][metric][str_k]
						finetuned_val = finetuned_dict[model_name][metric][str_k]
						improvement = ((finetuned_val - pretrained_val) / pretrained_val) * 100
						improvements.append(improvement)
				
				if improvements:
					avg_improvement = sum(improvements) / len(improvements)
					print(f"  {metric}: Average improvement across all K values: {avg_improvement:+.2f}%")
	
	print(f"\n{'='*80}")

def plot_comparison_metrics_detailed(
		dataset_name: str,
		pretrained_img2txt_dict: dict,
		pretrained_txt2img_dict: dict,
		finetuned_img2txt_dict: dict,
		finetuned_txt2img_dict: dict,
		model_name: str,  # e.g., 'ViT-B/32'
		finetune_strategy: str,  # e.g., 'LoRA'
		topK_values: list,
		fname_prefix: str="Comparison_Metrics",
		fname: str="comparison.png",
		figure_size=(15, 8),
		DPI: int=300,
	):
		metrics = ["mP", "mAP", "Recall"]
		modes = ["Image-to-Text", "Text-to-Image"]
		all_model_architectures = ['RN50', 'RN101', 'RN50x4', 'RN50x16', 'RN50x64', 'ViT-B/32', 'ViT-B/16', 'ViT-L/14', 'ViT-L/14@336px']
		model_name_idx = all_model_architectures.index(model_name) if model_name in all_model_architectures else 0
		model_colors = plt.cm.tab10.colors
		
		# Create separate figures for each mode
		for i, mode in enumerate(modes):
				# Create a new figure for each mode
				fig, axes = plt.subplots(1, 3, figsize=figure_size, constrained_layout=True)
				
				# Set a descriptive title for the figure
				fig.suptitle(
						f"{dataset_name} Dataset - {mode} Retrieval Performance\n"
						f"Pre-trained CLIP {model_name} vs. {finetune_strategy.capitalize()} Fine-tuning",
						fontsize=14,
						fontweight='bold',
				)
				
				# Select the appropriate dictionaries
				pretrained_dict = pretrained_img2txt_dict if mode == "Image-to-Text" else pretrained_txt2img_dict
				finetuned_dict = finetuned_img2txt_dict if mode == "Image-to-Text" else finetuned_txt2img_dict
				
				# Track best improvement for annotation
				best_improvements = {metric: {'value': 0, 'k': 0} for metric in metrics}
				
				for j, metric in enumerate(metrics):
						ax = axes[j]
						
						# Create lists to store values for statistical annotations
						pretrained_values = []
						finetuned_values = []
						
						# Plot pre-trained model performance
						if model_name in pretrained_dict and metric in pretrained_dict[model_name]:
								k_values = sorted([int(k) for k in pretrained_dict[model_name][metric].keys() if int(k) in topK_values])
								values = [pretrained_dict[model_name][metric][str(k)] for k in k_values]
								pretrained_values = values
								
								pretrained_line, = ax.plot(
										k_values,
										values,
										label=f"Pre-trained",
										color=model_colors[model_name_idx],
										marker='o',
										linestyle='--',
										linewidth=2,
										markersize=5,
										alpha=0.7,
								)
						
						# Plot fine-tuned model performance
						if model_name in finetuned_dict and metric in finetuned_dict[model_name]:
								k_values = sorted([int(k) for k in finetuned_dict[model_name][metric].keys() if int(k) in topK_values])
								values = [finetuned_dict[model_name][metric][str(k)] for k in k_values]
								finetuned_values = values
								
								finetuned_line, = ax.plot(
										k_values,
										values,
										label=f"{finetune_strategy} Fine-tuned",
										color=model_colors[model_name_idx],
										marker='s',
										linestyle='-',
										linewidth=2,
										markersize=5
								)
								
								# Add improvement percentages at key points
								if model_name in pretrained_dict and metric in pretrained_dict[model_name]:
										# Calculate improvement at all K values
										all_improvements = []
										for k_idx, k in enumerate(k_values):
												if str(k) in pretrained_dict[model_name][metric]:
														pretrained_val = pretrained_dict[model_name][metric][str(k)]
														finetuned_val = values[k_idx]
														improvement = ((finetuned_val - pretrained_val) / pretrained_val) * 100
														all_improvements.append((k, improvement))
														
														# Track the best improvement
														if improvement > best_improvements[metric]['value']:
																best_improvements[metric]['value'] = improvement
																best_improvements[metric]['k'] = k
										
										# Annotate key improvement points (top 3 improvements)
										sorted_improvements = sorted(all_improvements, key=lambda x: abs(x[1]), reverse=True)
										for idx, (k, improvement) in enumerate(sorted_improvements[:2]):  # Annotate top 2 improvements
												k_idx = k_values.index(k)
												finetuned_val = values[k_idx]
												
												# Set color based on improvement value
												text_color = 'darkgreen' if improvement >= 0 else 'red'
												
												# Place annotations to the right with slight upward offset
												ax.annotate(
														f"{'+' if improvement >= 0 else ''}{improvement:.1f}% @K={k}",
														xy=(k, finetuned_val),
														xytext=(5, 5 + idx * 15),  # Offset to avoid overlap
														textcoords='offset points',
														fontsize=8.5,
														fontweight='bold',
														color=text_color,
														bbox=dict(
																facecolor='white',
																edgecolor='none',
																alpha=0.7,
																pad=0.3
														),
														arrowprops=dict(
																arrowstyle="->",
																color=text_color,
																shrinkA=5,
																shrinkB=5,
																alpha=0.7
														)
												)
						
						# Add statistical analysis summary if we have both pretrained and finetuned values
						if pretrained_values and finetuned_values and len(pretrained_values) == len(finetuned_values):
								# Calculate average improvement
								avg_improvement = sum([((f - p) / p) * 100 for p, f in zip(pretrained_values, finetuned_values)]) / len(pretrained_values)
								
								# Calculate maximum improvement
								max_improvement = max([((f - p) / p) * 100 for p, f in zip(pretrained_values, finetuned_values)])
								max_k = k_values[np.argmax([((f - p) / p) * 100 for p, f in zip(pretrained_values, finetuned_values)])]
								
								# Add text box with statistics
								stat_text = (
										f"Average Improvement: {avg_improvement:.1f}%\n"
										f"Maximum Improvement: {max_improvement:.1f}% @K={max_k}"
								)
								
								# Add the statistics box in upper left or right corner
								x_pos = 0.05 if avg_improvement > 0 else 0.55  # Left if positive, right if negative
								ax.text(
										x_pos, 0.95, stat_text,
										transform=ax.transAxes,
										fontsize=8,
										verticalalignment='top',
										bbox=dict(
												boxstyle='round,pad=0.5',
												facecolor='white',
												alpha=0.8,
												edgecolor='gray'
										)
								)
						
						# Configure axes
						ax.set_xlabel('K', fontsize=12)
						ax.set_ylabel(f'{metric}@K', fontsize=12)
						ax.set_title(f'{metric}@K', fontsize=14)
						ax.grid(True, linestyle='--', alpha=0.7)
						ax.set_xticks(topK_values)
						
						# Set y-axis limits based on data
						all_values = []
						if model_name in pretrained_dict and metric in pretrained_dict[model_name]:
								all_values.extend([pretrained_dict[model_name][metric][str(k)] for k in k_values if str(k) in pretrained_dict[model_name][metric]])
						if model_name in finetuned_dict and metric in finetuned_dict[model_name]:
								all_values.extend([finetuned_dict[model_name][metric][str(k)] for k in k_values if str(k) in finetuned_dict[model_name][metric]])
						
						if all_values:
								min_val = min(all_values)
								max_val = max(all_values)
								padding = 0.1 * (max_val - min_val) if max_val > min_val else 0.1
								ax.set_ylim(bottom=max(0, min_val - padding), top=min(1.0, max_val + padding))
						
						# Add legend to first subplot only
						if j == 0:
								ax.legend(fontsize=10, loc='lower right')
				
				# Add a summary of best improvements across metrics at the bottom of the figure
				summary = "\n".join([
						f"Best {metric} improvement: {best_improvements[metric]['value']:.1f}% at K={best_improvements[metric]['k']}"
						for metric in metrics
				])
				fig.text(
						0.5, 0.01, 
						summary,
						ha='center',
						fontsize=9,
						bbox=dict(
								boxstyle='round,pad=0.5',
								facecolor='lightyellow',
								alpha=0.8,
								edgecolor='gray'
						)
				)
				
				# Save the figure for this mode
				plt.savefig(fname=f"{fname_prefix}_{mode.replace('-', '_')}.png", dpi=DPI, bbox_inches='tight')
				plt.close(fig)
				
		# Create an additional summary plot showing the relative percentage improvements
		fig, axes = plt.subplots(1, 3, figsize=figure_size, constrained_layout=True)
		fig.suptitle(
				f"{dataset_name} Dataset - Relative Improvement from Fine-tuning\n"
				f"CLIP {model_name} with {finetune_strategy.capitalize()} Strategy",
				fontsize=14,
				fontweight='bold',
		)
		
		for j, metric in enumerate(metrics):
				ax = axes[j]
				
				# Extract improvement percentages for both modes
				improvements_by_mode = {}
				
				for mode in modes:
						pretrained_dict = pretrained_img2txt_dict if mode == "Image-to-Text" else pretrained_txt2img_dict
						finetuned_dict = finetuned_img2txt_dict if mode == "Image-to-Text" else finetuned_txt2img_dict
						
						if (model_name in pretrained_dict and metric in pretrained_dict[model_name] and
								model_name in finetuned_dict and metric in finetuned_dict[model_name]):
								
								k_values = sorted([int(k) for k in pretrained_dict[model_name][metric].keys() if int(k) in topK_values])
								improvements = []
								
								for k in k_values:
										str_k = str(k)
										if str_k in pretrained_dict[model_name][metric] and str_k in finetuned_dict[model_name][metric]:
												pretrained_val = pretrained_dict[model_name][metric][str_k]
												finetuned_val = finetuned_dict[model_name][metric][str_k]
												improvement = ((finetuned_val - pretrained_val) / pretrained_val) * 100
												improvements.append(improvement)
								
								improvements_by_mode[mode] = {
										'k_values': k_values,
										'improvements': improvements
								}
				
				# Plot improvements for each mode
				bar_width = 0.35
				for mode_idx, mode in enumerate(modes):
						if mode in improvements_by_mode:
								k_values = improvements_by_mode[mode]['k_values']
								improvements = improvements_by_mode[mode]['improvements']
								
								x_positions = np.array(range(len(k_values))) + (mode_idx - 0.5) * bar_width
								bars = ax.bar(
										x_positions,
										improvements,
										bar_width,
										label=mode,
										color=model_colors[mode_idx],
										alpha=0.7
								)
								
								# Add value labels on top of bars
								for bar_idx, bar in enumerate(bars):
										height = bar.get_height()
										align = 'center'
										va = 'bottom' if height >= 0 else 'top'
										
										ax.text(
												bar.get_x() + bar.get_width() / 2,
												height + (5 if height >= 0 else -5),
												f"{height:.1f}%",
												ha=align,
												va=va,
												fontsize=8,
												rotation=90,
												color='black'
										)
				
				# Configure axes
				ax.set_xlabel('K', fontsize=12)
				ax.set_ylabel('Relative Improvement (%)', fontsize=12)
				ax.set_title(f'{metric}@K Improvement', fontsize=14)
				ax.grid(True, linestyle='--', alpha=0.7, axis='y')
				
				# Set x-axis ticks to K values
				if any(improvements_by_mode.values()):
						# Use first available mode's K values for x-axis labels
						first_mode = next(iter(improvements_by_mode.values()))
						ax.set_xticks(range(len(first_mode['k_values'])))
						ax.set_xticklabels([f"K={k}" for k in first_mode['k_values']])
				
				# Add zero line for reference
				ax.axhline(y=0, color='black', linestyle='-', alpha=0.5)
				
				# Add legend to first subplot only
				if j == 0:
						ax.legend(fontsize=10)
		
		# Save the improvement summary figure
		plt.savefig(
			fname=f"{fname_prefix}_Relative_Improvements.png",
			dpi=DPI, 
			bbox_inches='tight',
		)
		plt.close(fig)



class EarlyStopping:
	def __init__(
			self,
			patience: int = 5, # epochs to wait before stopping the training
			min_delta: float = 1e-3, # minimum difference between new and old loss to count as improvement
			cumulative_delta: float = 0.01,
			window_size: int = 5,
			mode: str = 'min',
			min_epochs: int = 5,
			restore_best_weights: bool = True,
		):
		"""
		Args:
			patience: Number of epochs to wait before early stopping
			min_delta: Minimum change in monitored value to qualify as an improvement
			cumulative_delta: Minimum cumulative improvement over window_size epochs
			window_size: Size of the window for tracking improvement trends
			mode: 'min' for loss, 'max' for metrics like accuracy
			min_epochs: Minimum number of epochs before early stopping can trigger
			restore_best_weights: Whether to restore model to best weights when stopped
		"""

		# Validate inputs
		if mode not in ["min", "max"]:
			raise ValueError(f"Invalid mode: {mode}. Must be 'min' or 'max'.")
		if window_size < 0:
			raise ValueError(f"Invalid window_size: {window_size}. Must be ≥ 0.")

		self.patience = patience
		self.min_delta = min_delta
		self.cumulative_delta = cumulative_delta
		self.window_size = window_size
		self.mode = mode
		self.min_epochs = min_epochs
		self.restore_best_weights = restore_best_weights

		self.sign = 1 if mode == 'min' else -1
		self.reset()
		
	def reset(self):
		self.best_score = None
		self.best_weights = None
		self.counter = 0
		self.stopped_epoch = 0
		self.value_history = []
		self.improvement_history = []
		self.best_epoch = 0

	def is_improvement(
			self,
			current_value: float,
		) -> bool:
		if self.best_score is None:
			return True
		improvement = (self.best_score - current_value) * self.sign
		improved = improvement > self.min_delta
		print(f"\tImprovement(w.r.t. best score={self.best_score}): {improvement} > min_delta: {self.min_delta}: {improved}")
		return improved
	
	def calculate_trend(self) -> float:
		"""
			Calculate improvement trend over window.
			Returns inf (mode='min') or -inf (mode='max') if history is shorter than window_size,
			effectively disabling window-based stopping until enough epochs have passed.
		"""
		if self.window_size == 0:
			return float("inf") if self.mode == "min" else float("-inf")

		if len(self.value_history) < self.window_size:
			return float('inf') if self.mode == 'min' else float('-inf')

		window = self.value_history[-self.window_size:]

		# # Calculate the trend over the window:
		# if self.mode == 'min':
		# 	return sum(window[i] - window[i+1] for i in range(len(window)-1))
		# return sum(window[i+1] - window[i] for i in range(len(window)-1))

		# simple trend calculation:
		if self.mode == 'min':
			return window[0] - window[-1]  # Total improvement over the window
		else:
			return window[-1] - window[0] # For accuracy-like metrics, we want to see the increase
	
	def should_stop(
			self,
			current_value: float, 
			model: torch.nn.Module, 
			epoch: int,
		) -> bool:
		"""
		Enhanced stopping decision based on multiple criteria.
		
		Args:
				current_value: Current value of the monitored metric (e.g., validation loss).
				model: The model being trained.
				epoch: Current epoch number.
		
		Returns:
				bool: Whether to stop training.
		"""
		self.value_history.append(current_value)
		if epoch < self.min_epochs:
			print(f"Epoch {epoch+1}: Still less than minimum epochs. Skipping early stopping (min_epochs={self.min_epochs})")
			return False
		
		if self.is_improvement(current_value):
			print(f"\tImprovement detected (current: {current_value}, best: {self.best_score})")
			self.best_score = current_value
			self.stopped_epoch = epoch
			self.best_epoch = epoch
			if self.restore_best_weights:
				self.best_weights = {k: v.clone().detach() for k, v in model.state_dict().items()}
			self.counter = 0
			self.improvement_history.append(True)
		else:
			print(
				f"\tNO improvement detected! (current={current_value}, best={self.best_score}) "
				f"absolute difference: {abs(current_value - self.best_score)} "
				f"=> Incrementing counter (current counter={self.counter})"
			)
			self.counter += 1
			self.improvement_history.append(False)
		
		trend = self.calculate_trend()
		cumulative_improvement = abs(trend) if len(self.value_history) >= self.window_size else float('inf')
		print(f">> Trend: {trend} | Cumulative Improvement: {cumulative_improvement} (cumulative_delta={self.cumulative_delta})")
		
		should_stop = False
		if self.counter >= self.patience:
			print(f"Early stopping can be triggered since validation loss fails to improve for (patience={self.patience}) epochs.")
			should_stop = True
		
		if len(self.improvement_history) >= self.window_size:
			recent_improvements = sum(self.improvement_history[-self.window_size:])
			if recent_improvements == 0 and cumulative_improvement < self.cumulative_delta:
				print("Early stopping triggered (local optimum detected).")
				should_stop = True
		
		if should_stop and self.restore_best_weights and self.best_weights is not None:
			model.load_state_dict(self.best_weights)
			print("Restored best model weights.")
		
		return should_stop

	def get_best_score(self) -> float:
		return self.best_score
	
	def get_stopped_epoch(self) -> int:
		return self.stopped_epoch

	def get_best_epoch(self) -> int:
		return self.best_epoch

def should_transition_phase(
		losses: list[float],
		window: int,
		best_loss: float,
		best_loss_threshold: float = 1e-3,
		volatility_threshold: float = 10.0,  	# High volatility threshold (CV%)
		slope_threshold: float = 0.0,        	# Slope must be > this to indicate increase
		pairwise_imp_threshold: float = 5e-3  # Minimum pairwise improvement
	) -> bool:
	
	if len(losses) < window:
		print(f"<!> Not enough loss data ({len(losses)} < {window} epochs) to evaluate phase transition.")
		return False
	
	last_window = losses[-window:]
	current_loss = last_window[-1]

	# --- METRIC CALCULATIONS ---
	# 1. Volatility (Coefficient of Variation)
	mean_loss = np.mean(last_window)
	std_loss = np.std(last_window)
	cv = (std_loss / mean_loss) * 100 if mean_loss != 0 else 0  # Volatility in %

	# 2. Pairwise Improvement (average improvement per step)
	pairwise_diffs = [last_window[i] - last_window[i+1] for i in range(len(last_window)-1)]
	pairwise_imp_avg = np.mean(pairwise_diffs) if pairwise_diffs else 0

	# 3. Trend Slope (using linear regression)
	def compute_slope(losses):
			x = np.arange(len(losses))
			A = np.vstack([x, np.ones(len(x))]).T
			m, c = np.linalg.lstsq(A, losses, rcond=None)[0]
			return m  # Slope
	
	slope = compute_slope(last_window)

	# 4. Proximity to best loss
	close_to_best = abs(current_loss - best_loss) < best_loss_threshold

	# --- DECISION LOGIC ---
	transition = False
	reasons = []

	# Check volatility
	if cv >= volatility_threshold:
			transition = True
			reasons.append(f"High volatility (CV={cv:.3f}%)")

	# Check upward trend (loss increasing)
	if slope > slope_threshold:
			transition = True
			reasons.append(f"Positive slope (slope={slope})")

	# Check insufficient improvement and not near best loss
	if (pairwise_imp_avg < pairwise_imp_threshold) and (not close_to_best):
			transition = True
			reasons.append(f"Low improvement ({pairwise_imp_avg} < {pairwise_imp_threshold})")

	# --- DEBUGGING OUTPUTS ---
	print(f"\nPhase Transition Evaluation (Window={window}):")
	print(f"Last {window} Losses:\n{last_window}")
	print(f"\tCurrent Loss: {current_loss} | Best Loss: {best_loss}")
	print(f"\tVolatility (CV%): {cv:.3f}% | Pairwise Improvement: {pairwise_imp_avg}")
	print(f"\tTrend Slope: {slope} (Positive = increasing loss)")
	print(f"\tClose to best loss? {close_to_best}")

	if transition:
		print(f"==>> Transition Required! Reasons: {', '.join(reasons)}")
	else:
		print("==>> No transition needed: Stable and improving.")
	print("-"*100)
	return transition

def handle_phase_transition(
		current_phase: int,
		initial_lr: float,
		max_phases: int,
		scheduler,
		window_size: int,  # Add window_size parameter
		current_loss: float,  # Add current validation loss
		best_loss: float,  # Add best observed loss
	):

	# Calculate adaptive LR reduction factor
	loss_ratio = current_loss / best_loss if best_loss > 0 else 1.0
	window_factor = max(0.5, min(2.0, 10/window_size))  # 0.5-2.0 range
	
	if current_phase >= max_phases - 1:
		# Final phase uses dynamic minimum LR
		new_lr = initial_lr * (0.1 * window_factor)
		print(f"Final phase LR: {new_lr:.2e} (window factor: {window_factor})")
		return current_phase, new_lr
	
	# Dynamic phase-based reduction with window consideration
	phase_factor = 0.8 ** (current_phase / (window_size/5))  # Scaled by window
	new_lr = initial_lr * max(0.05, phase_factor * loss_ratio)  # Never <5% of initial
	
	# Update scheduler
	if isinstance(scheduler, lr_scheduler.OneCycleLR):
		scheduler.max_lr = new_lr
		scheduler.base_lrs = [new_lr] * len(scheduler.base_lrs)
	
	for param_group in scheduler.optimizer.param_groups:
		param_group['lr'] = new_lr
	
	print(
		f"Phase {current_phase+1} LR: {new_lr:.2e} | "
		f"Factors: phase={phase_factor}, window={window_factor}, "
		f"loss={loss_ratio}"
	)	
	return current_phase + 1, new_lr

def progressive_unfreeze_finetune(
		model: torch.nn.Module,
		train_loader: DataLoader,
		validation_loader: DataLoader,
		num_epochs: int,
		nw: int,
		print_every: int,
		initial_learning_rate: float,
		weight_decay: float,
		device: str,
		results_dir: str,
		window_size: int,
		patience: int = 10,
		min_delta: float = 1e-3,
		cumulative_delta: float = 5e-3,
		minimum_epochs: int = 20,
		top_k_values: List[int] = [1, 5, 10, 15, 20],
		layer_groups_to_unfreeze: List[str] = ['visual_frontend', 'visual_transformer', 'text_frontend', 'text_transformer', 'projections'],
	) -> Dict[str, any]:

	# Input validation
	if not train_loader or not validation_loader:
		raise ValueError("Train and validation loaders must not be empty.")
	
	# Initialize early stopping
	early_stopping = EarlyStopping(
		patience=patience,
		min_delta=min_delta,
		cumulative_delta=cumulative_delta,
		window_size=window_size,
		mode='min',
		min_epochs=minimum_epochs,
		restore_best_weights=True,
	)
	
	# Extract dataset name
	try:
		dataset_name = validation_loader.dataset.dataset.__class__.__name__
	except AttributeError:
		dataset_name = getattr(validation_loader.dataset, 'dataset_name', 'Unknown')
	
	mode = inspect.stack()[0].function
	model_arch = model.name
	model_name = model.__class__.__name__
	
	# just for debugging:
	# for name, param in model.named_parameters():
	# 	print(f"{name} => {param.shape} {param.requires_grad}")
	
	print(f"{mode} {model_name} {model_arch} {dataset_name} {num_epochs} Epoch(s) {device} [x{nw} cores]".center(160, "-"))

	if torch.cuda.is_available():
		print(f"{torch.cuda.get_device_name(device)}".center(160, " "))
	
	# Find dropout value
	dropout_val = 0.0
	for name, module in model.named_modules():
		if isinstance(module, torch.nn.Dropout):
			dropout_val = module.p
			break
	
	unfreeze_percentages = get_unfreeze_pcts_hybrid(
		model=model,
		train_loader=train_loader,
		min_phases=7,
		max_phases=15,
	)

	unfreeze_schedule = get_unfreeze_schedule(
		model=model,
		unfreeze_percentages=unfreeze_percentages,
		layer_groups_to_unfreeze=layer_groups_to_unfreeze,
	)

	mdl_fpth = os.path.join(
		results_dir,
		f"{dataset_name}_{mode}_{model_name}_{re.sub('/', '', model_arch)}_"
		f"dropout_{dropout_val}_init_lr_{initial_learning_rate:.1e}_wd_{weight_decay:.1e}.pth"
	)
	
	criterion = torch.nn.CrossEntropyLoss()

	scaler = torch.amp.GradScaler(
		device=device,
		init_scale=2**16,
		growth_factor=2.0,
		backoff_factor=0.5,
		growth_interval=2000,
	)

	optimizer = AdamW(
		params=filter(lambda p: p.requires_grad, model.parameters()),
		lr=initial_learning_rate,
		betas=(0.9, 0.98),
		eps=1e-6,
		weight_decay=weight_decay,
	)

	scheduler = lr_scheduler.OneCycleLR(
		optimizer=optimizer,
		max_lr=initial_learning_rate,
		steps_per_epoch=len(train_loader),
		epochs=num_epochs,
		pct_start=0.1,
		anneal_strategy='cos',
	)

	training_losses = []
	metrics_for_all_epochs = []
	img2txt_metrics_list = []
	txt2img_metrics_list = []
	global_patience = int(minimum_epochs * 1.5) # Total epochs without improvement across phases
	global_counter = 0
	global_best_loss = float('inf')
	best_val_loss = float('inf')
	best_img2txt_metrics = None
	best_txt2img_metrics = None
	current_phase = 0
	epochs_in_current_phase = 0
	min_epochs_per_phase = 5

	# global minimum number of epochs that must be completed 
	# before any phase transition can occur:
	min_epochs_before_transition = min(window_size, minimum_epochs)

	min_phases_before_stopping = 3 # ensure model progresses through at least 3 phases (unfreezing 60% of transformer blocks) before early stopping can trigger
	layer_cache = {} # Cache for layer freezing status
	learning_rate = None

	train_start_time = time.time()
	for epoch in range(num_epochs):
		torch.cuda.empty_cache()
		epochs_in_current_phase += 1 # Increment the epoch counter for the current phase
		print(f"Epoch [{epoch+1}/{num_epochs}] GPU Memory usage: {torch.cuda.memory_allocated(device) / 1024**3:.2f} GB")
		print(
			f"epoch: {epoch} min_epochs_before_transition: {min_epochs_before_transition} "
			f"epoch >= min_epochs_before_transition: {epoch >= min_epochs_before_transition}\n"
			f"epochs_in_current_phase: {epochs_in_current_phase} min_epochs_per_phase: {min_epochs_per_phase} "
			f"epochs_in_current_phase >= min_epochs_per_phase: {epochs_in_current_phase >= min_epochs_per_phase}\n"
			f"epoch >= min_epochs_before_transition and epochs_in_current_phase >= min_epochs_per_phase: "
			f"{epoch >= min_epochs_before_transition and epochs_in_current_phase >= min_epochs_per_phase}"
		)

		# Phase transition logic
		if epoch >= min_epochs_before_transition and epochs_in_current_phase >= min_epochs_per_phase:
			img2txt_accs = [metrics["img2txt_acc"] for metrics in metrics_for_all_epochs]
			txt2img_accs = [metrics["txt2img_acc"] for metrics in metrics_for_all_epochs]
			avg_accs = [(img + txt) / 2 for img, txt in zip(img2txt_accs, txt2img_accs)]

			# should_transition = should_transition_phase(
			# 	losses=[metrics["val_loss"] for metrics in metrics_for_all_epochs],
			# 	accuracies=None,#avg_accs,
			# 	loss_threshold=min_delta,
			# 	accuracy_threshold=5e-5,
			# 	best_loss_threshold=1e-3,
			# 	window=window_size,
			# 	best_loss=best_val_loss,
			# )

			should_transition = should_transition_phase(
				losses=[metrics["val_loss"] for metrics in metrics_for_all_epochs],
				window=window_size,
				best_loss=best_val_loss,
				best_loss_threshold=1e-3,
			)

			if should_transition:
				current_phase, learning_rate = handle_phase_transition(
					current_phase=current_phase,
					initial_lr=initial_learning_rate,
					max_phases=len(unfreeze_schedule),
					scheduler=scheduler,
					window_size=window_size,
					current_loss=metrics_for_all_epochs[-1]["val_loss"],
					best_loss=best_val_loss,
				)
				epochs_in_current_phase = 0  # Reset the counter after transitioning
				early_stopping.reset() # Reset early stopping after phase transition (between phases)

				# Update optimizer with new learning rate
				for param_group in optimizer.param_groups:
					param_group['lr'] = learning_rate

				scheduler.base_lrs = [learning_rate] * len(scheduler.base_lrs)
				scheduler.max_lr = learning_rate

		# Unfreeze layers for current phase
		unfreeze_layers(
			model=model,
			strategy=unfreeze_schedule,
			phase=current_phase,
			cache=layer_cache,
		)
		
		model.train()
		epoch_loss = 0.0
		for bidx, (images, tokenized_labels, labels_indices) in enumerate(train_loader):
			optimizer.zero_grad(set_to_none=True) # Clear gradients at start of each epoch

			images = images.to(device, non_blocking=True)
			tokenized_labels = tokenized_labels.to(device, non_blocking=True)
			
			with torch.amp.autocast(device_type=device.type, enabled=True): # Automatic Mixed Precision (AMP) backpropagation
				logits_per_image, logits_per_text = model(images, tokenized_labels)
				ground_truth = torch.arange(len(images), dtype=torch.long, device=device)
				loss_img = criterion(logits_per_image, ground_truth)
				loss_txt = criterion(logits_per_text, ground_truth)
				total_loss = 0.5 * (loss_img + loss_txt)

			scaler.scale(total_loss).backward()
			torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
			scaler.step(optimizer)
			scaler.update()
			scheduler.step()
			
			if bidx % print_every == 0 or bidx + 1 == len(train_loader):
				print(f"Batch [{bidx+1}/{len(train_loader)}] Loss: {total_loss.item():.7f}")
			
			epoch_loss += total_loss.item()
		avg_training_loss = epoch_loss / len(train_loader)
		training_losses.append(avg_training_loss)
		
		# Evaluate on validation set
		metrics_per_epoch = evaluate_loss_and_accuracy(
			model=model,
			validation_loader=validation_loader,
			criterion=criterion,
			device=device,
			topK_values=top_k_values,
		)
		metrics_for_all_epochs.append(metrics_per_epoch)
		
		# Compute retrieval metrics
		img2txt_metrics, txt2img_metrics = evaluate_retrieval_performance(
			model=model,
			validation_loader=validation_loader,
			device=device,
			topK_values=top_k_values,
		)

		img2txt_metrics_list.append(img2txt_metrics)
		txt2img_metrics_list.append(txt2img_metrics)
		print(
			f'@ Epoch {epoch + 1}:\n'
			f'\t[LOSS] {mode}: {avg_training_loss:.5f} | Valid: {metrics_per_epoch.get("val_loss"):.8f}\n'
			f'\tIn-batch Validation Accuracy [text retrieval per image]: {metrics_per_epoch.get("img2txt_acc")} '
			f'[image retrieval per text]: {metrics_per_epoch.get("txt2img_acc")}'
		)

		# Checkpointing
		current_val_loss = metrics_per_epoch["val_loss"]
		checkpoint = {
			"epoch": epoch,
			"model_state_dict": model.state_dict(),
			"optimizer_state_dict": optimizer.state_dict(),
			"scheduler_state_dict": scheduler.state_dict(),
			"best_val_loss": best_val_loss,
		}
		if current_val_loss < best_val_loss - early_stopping.min_delta:
			# print(f"New best model found: (current loss: {current_val_loss} < best loss: {best_val_loss})")
			best_val_loss = current_val_loss
			checkpoint.update({"best_val_loss": best_val_loss})
			torch.save(checkpoint, mdl_fpth)
			best_img2txt_metrics = img2txt_metrics
			best_txt2img_metrics = txt2img_metrics

		# Early stopping (per-phase)
		if early_stopping.should_stop(current_val_loss, model, epoch):
			if current_phase >= min_phases_before_stopping:
				print(f"[Per Phase] Early stopping at epoch {epoch + 1}. Best loss: {early_stopping.get_best_score()}")
				break
			else:
				print(
					f"[Per Phase] Early stopping condition met at epoch {epoch + 1}! "
					f"but delaying until minimum phases ({min_phases_before_stopping}) are reached. "
					f"Current phase: {current_phase}"
				)
		
		# Global Early Stopping
		if current_val_loss < global_best_loss - min_delta:
			global_best_loss = current_val_loss
			global_counter = 0
		else:
			global_counter += 1
		if global_counter >= global_patience and current_phase >= min_phases_before_stopping:
			print(f"Global early stopping triggered after (global_patience={global_patience}) epochs without improvement.")
			break

		print("-" * 140)

	print(f"Elapsed_t: {time.time() - train_start_time:.1f} sec".center(170, "-"))

	file_base_name = (
		f"{dataset_name}_{mode}_{model_name}_{re.sub('/', '', model_arch)}_"
		f"ep_{len(training_losses)}_"
		f"wd_{weight_decay:.1e}_"
		f"bs_{train_loader.batch_size}_"
		f"dropout_{dropout_val}_"
		f"init_lr_{initial_learning_rate:.1e}"
	)

	if learning_rate is not None:
		file_base_name += f"_final_lr_{learning_rate:.1e}"


	plot_paths = {
		"losses": os.path.join(results_dir, f"{file_base_name}_losses.png"),
		"val_acc": os.path.join(results_dir, f"{file_base_name}_top1_accuracy.png"),
		"img2txt_topk": os.path.join(results_dir, f"{file_base_name}_img2txt_topk_accuracy.png"),
		"txt2img_topk": os.path.join(results_dir, f"{file_base_name}_txt2img_topk_accuracy.png"),
		"mrr": os.path.join(results_dir, f"{file_base_name}_mrr.png"),
		"cs": os.path.join(results_dir, f"{file_base_name}_cos_sim.png"),
		"retrieval_per_epoch": os.path.join(results_dir, f"{file_base_name}_retrieval_metrics_per_epoch.png"),
		"retrieval_best": os.path.join(results_dir, f"{file_base_name}_retrieval_metrics_best_model_per_k.png"),
	}

	plot_loss_accuracy(
		dataset_name=dataset_name,
		train_losses=training_losses,
		val_losses=[metrics["val_loss"] for metrics in metrics_for_all_epochs],
		val_acc_img2txt_list=[metrics["img2txt_acc"] for metrics in metrics_for_all_epochs],
		val_acc_txt2img_list=[metrics["txt2img_acc"] for metrics in metrics_for_all_epochs],
		img2txt_topk_accuracy_list=[metrics["img2txt_topk_acc"] for metrics in metrics_for_all_epochs],
		txt2img_topk_accuracy_list=[metrics["txt2img_topk_acc"] for metrics in metrics_for_all_epochs],
		mean_reciprocal_rank_list=[metrics["mean_reciprocal_rank"] for metrics in metrics_for_all_epochs],
		cosine_similarity_list=[metrics["cosine_similarity"] for metrics in metrics_for_all_epochs],
		losses_file_path=plot_paths["losses"],
		accuracy_file_path=plot_paths["val_acc"],
		img2txt_topk_accuracy_file_path=plot_paths["img2txt_topk"],
		txt2img_topk_accuracy_file_path=plot_paths["txt2img_topk"],
		mean_reciprocal_rank_file_path=plot_paths["mrr"],
		cosine_similarity_file_path=plot_paths["cs"],
	)

	plot_retrieval_metrics_per_epoch(
		dataset_name=dataset_name,
		image_to_text_metrics_list=img2txt_metrics_list,
		text_to_image_metrics_list=txt2img_metrics_list,
		fname=plot_paths["retrieval_per_epoch"],
	)

	plot_retrieval_metrics_best_model(
		dataset_name=dataset_name,
		image_to_text_metrics=best_img2txt_metrics,
		text_to_image_metrics=best_txt2img_metrics,
		fname=plot_paths["retrieval_best"],
	)

############################################ 27.03.2025 ############################################
def should_transition_phase_original(
	losses: List[float],
	accuracies: List[float] = None,
	loss_threshold: float = 5e-3,
	accuracy_threshold: float = 1e-3,
	best_loss_threshold: float = 1e-3,
	window: int = 10,
	best_loss: Optional[float] = None,
) -> bool:
"""
Determines if a phase transition is needed based on loss and accuracy trends.

Args:
	losses: List of training losses per epoch.
	accuracies: Optional list of validation accuracies per epoch.
	loss_threshold: Minimum cumulative loss improvement to avoid plateau.
	accuracy_threshold: Minimum cumulative accuracy improvement to avoid plateau.
	best_loss_threshold: Threshold for closeness to best loss.
	window: Number of epochs to evaluate trends over.
	best_loss: Optional best loss achieved so far.

Returns:
	bool: True if phase transition is required, False otherwise.
"""

if len(losses) < window:
	print(f"<!> Not enough loss data ({len(losses)} < {window} windows) to evaluate phase transition.")
	return False

# Loss analysis
last_window_losses = losses[-window:]

last_window_losses_mean = np.mean(last_window_losses)
last_window_losses_std = np.std(last_window_losses)
last_window_losses_cv = (last_window_losses_std / last_window_losses_mean) * 100 if last_window_losses_mean != 0 else 0

cumulative_loss_improvement = last_window_losses[0] - last_window_losses[-1]  # Positive = improvement
loss_trend = last_window_losses[-1] - last_window_losses[0]  # Positive = worsening
close_to_best = best_loss is not None and abs(last_window_losses[-1] - best_loss) < best_loss_threshold
loss_plateau = abs(cumulative_loss_improvement) < loss_threshold
sustained_improvement = cumulative_loss_improvement > loss_threshold  # Significant continuous improvement

pairwise_improvements = [last_window_losses[i] - last_window_losses[i+1] for i in range(len(last_window_losses)-1)]
average_improvement = np.mean(pairwise_improvements) if pairwise_improvements else 0.0 # positive → improvement

# Accuracy analysis
acc_plateau = False
cumulative_acc_improvement = None
if accuracies is not None and len(accuracies) >= window:
	last_window_accs = accuracies[-window:]
	cumulative_acc_improvement = last_window_accs[-1] - last_window_accs[0]  # Positive = improvement
	acc_plateau = abs(cumulative_acc_improvement) < accuracy_threshold

# Detailed debugging prints
print(f"\nPhase transition analysis over {window} Window Losses:")
print(f"Window Losses[{len(last_window_losses)}]/total losses[{len(losses)}]: Coefficient of Variation: {last_window_losses_cv:.3f}%")
print(last_window_losses)
print(
	f"\t|Cumulative loss improvement| = {abs(cumulative_loss_improvement)} "
	f"=> Loss plateau (<{loss_threshold}): {loss_plateau}"
)
print(
	f"\tCumulative loss improvement(first-last) = {cumulative_loss_improvement} "
	f"=> Sustained Improvement (>{loss_threshold}): {sustained_improvement}"
)
print(f"\tLoss trend(last-first): {loss_trend} (>0 worsening: {loss_trend > 0})")
print(
	f"\tCurrent loss: {last_window_losses[-1]} best loss: {best_loss if best_loss is not None else 'N/A'} | "
	f"Close to best loss (absolute diff) [<{best_loss_threshold}]: {close_to_best} "
)
print(f"pairwise_improvements[{len(pairwise_improvements)}]:\n{pairwise_improvements}")
print(f"\tAverage pairwise lost improvement (>0 improvement): {average_improvement}")

if accuracies is not None and len(accuracies) >= window:
	print(f"\t{window} Window accuracies: {last_window_accs}")
	print(f"\tCumulative accuracy improvement: {cumulative_acc_improvement} (threshold: {accuracy_threshold})")
	print(f"\tAccuracy plateau: {acc_plateau}")
# else:
# 	print("\t<!> Accuracy data unavailable; relying solely on loss for phase transition.")

transition = False

# Transition logic
if loss_plateau:
	if loss_trend > 0:
		transition = True
		print(f"\t>> Decision: Transition due to active loss deterioration, regardless of proximity to best loss! (loss_trend: {loss_trend} > 0)")
	elif close_to_best is False and sustained_improvement is False:
		transition = True
		print("\t>> Decision: Transition due to stagnation without proximity to best loss")
	else:
		print(
			f"\t>> Decision: No transition! Close to best loss ({close_to_best}) | Sustained improvement ({sustained_improvement})"
			f"For transition: Close to best loss must be False and sustained improvement must be False."
		)
elif acc_plateau:
	transition = True
	print("\t>> Decision: Transition due to accuracy plateau")

print(f"==>> Phase Transition Required? {transition}\n")
return transition


def progressive_unfreeze_finetune_micro_batch(
	model: torch.nn.Module,
	train_loader: DataLoader,
	validation_loader: DataLoader,
	num_epochs: int,
	nw: int,
	print_every: int,
	learning_rate: float,
	weight_decay: float,
	device: str,
	results_dir: str,
	patience: int = 10,
	min_delta: float = 1e-4,
	cumulative_delta: float = 5e-3,
	minimum_epochs: int = 20,
	top_k_values: List[int] = [1, 5, 10, 15, 20],
	layer_groups_to_unfreeze: List[str] = ['visual_frontend', 'visual_transformer', 'text_frontend', 'text_transformer', 'projections'],
	min_epochs_before_transition: int = 5,
	accumulation_steps: int = 4, # Gradient accumulation to control the number of micro-batches 
) -> Dict[str, any]:

if not train_loader or not validation_loader:
	raise ValueError("Train and validation loaders must not be empty.")

window_size = max(5, int(0.1 * len(train_loader)))  # 10% of training batches

print(f"Training batch: {len(train_loader)}, window_size: {window_size}")

early_stopping = EarlyStopping(
	patience=patience,
	min_delta=min_delta,
	cumulative_delta=cumulative_delta,
	window_size=window_size,
	mode='min',
	min_epochs=minimum_epochs,
	restore_best_weights=True,
)

try:
		dataset_name = validation_loader.dataset.dataset.__class__.__name__
except AttributeError:
		dataset_name = getattr(validation_loader.dataset, 'dataset_name', 'Unknown')

# Create results directory
os.makedirs(results_dir, exist_ok=True)
mode = inspect.stack()[0].function
model_arch = model.name
model_name = model.__class__.__name__

print(f"{mode} {model_name} {model_arch} {dataset_name} {num_epochs} Epoch(s) {device} [x{nw} cores]".center(160, "-"))
if torch.cuda.is_available():
		print(f"{torch.cuda.get_device_name(device)}".center(160, " "))

# Find dropout value
dropout_val = 0.0
for name, module in model.named_modules():
		if isinstance(module, torch.nn.Dropout):
				dropout_val = module.p
				break

unfreeze_percentages = get_unfreeze_pcts_hybrid(
		model=model,
		train_loader=train_loader,
		min_phases=7,
		max_phases=15,
)
unfreeze_schedule = get_unfreeze_schedule(
		model=model,
		unfreeze_percentages=unfreeze_percentages,
		layer_groups_to_unfreeze=layer_groups_to_unfreeze,
)
mdl_fpth = os.path.join(
		results_dir,
		f"{dataset_name}_{mode}_{model_name}_{re.sub('/', '', model_arch)}_"
		f"dropout_{dropout_val}_lr_{learning_rate:.1e}_wd_{weight_decay:.1e}.pth"
)

# Initialize training components
criterion = torch.nn.CrossEntropyLoss()
scaler = torch.amp.GradScaler(
		device=device,
		init_scale=2**16,
		growth_factor=2.0,
		backoff_factor=0.5,
		growth_interval=2000,
)
optimizer = AdamW(
		params=filter(lambda p: p.requires_grad, model.parameters()),
		lr=learning_rate,
		betas=(0.9, 0.98),
		eps=1e-8,
		weight_decay=weight_decay,
)
scheduler = lr_scheduler.OneCycleLR(
		optimizer=optimizer,
		max_lr=learning_rate,
		steps_per_epoch=len(train_loader),
		epochs=num_epochs,
		pct_start=0.1,
		anneal_strategy='cos',
)

training_losses = []
metrics_for_all_epochs = []
img2txt_metrics_list = []
txt2img_metrics_list = []
train_start_time = time.time()
best_val_loss = float('inf')
best_img2txt_metrics = None
best_txt2img_metrics = None
current_phase = 0
epochs_in_current_phase = 0
min_epochs_per_phase = 5
max_epochs_per_phase = 15
initial_learning_rate = learning_rate
min_phases_before_stopping = 3  # Ensure model progresses through at least 3 phases before early stopping
layer_cache = {}  # Cache for layer freezing status
# Effective batch size and micro-batch size
effective_batch_size = train_loader.batch_size
micro_batch_size = effective_batch_size // accumulation_steps
if micro_batch_size == 0:
		micro_batch_size = 1
		accumulation_steps = effective_batch_size  # Adjust accumulation steps if batch size is too small
print(f"Effective Batch Size: {effective_batch_size}, Micro-Batch Size: {micro_batch_size}, Accumulation Steps: {accumulation_steps}")
for epoch in range(num_epochs):
		torch.cuda.empty_cache()
		print(f"Epoch [{epoch+1}/{num_epochs}] GPU Memory usage: {torch.cuda.memory_allocated(device) / 1024**3:.2f} GB")
		epochs_in_current_phase += 1
		# Phase transition logic
		if epoch >= min_epochs_before_transition and epochs_in_current_phase >= min_epochs_per_phase:
				img2txt_accs = [metrics["img2txt_acc"] for metrics in metrics_for_all_epochs]
				txt2img_accs = [metrics["txt2img_acc"] for metrics in metrics_for_all_epochs]
				avg_accs = [(img + txt) / 2 for img, txt in zip(img2txt_accs, txt2img_accs)]
				should_transition = should_transition_phase(
						losses=[metrics["val_loss"] for metrics in metrics_for_all_epochs],
						accuracies=avg_accs,
						loss_threshold=min_delta * 2,
						accuracy_threshold=1e-4,
						best_loss_threshold=min_delta * 5,
						window=window_size,
						best_loss=best_val_loss,
				)
				if should_transition:
						current_phase, learning_rate = handle_phase_transition(
								current_phase=current_phase,
								initial_lr=initial_learning_rate,
								max_phases=len(unfreeze_schedule),
								scheduler=scheduler,
						)
						epochs_in_current_phase = 0  # Reset the counter after transitioning
		
		# Unfreeze layers for current phase
		unfreeze_layers(
				model=model,
				strategy=unfreeze_schedule,
				phase=current_phase,
				cache=layer_cache,
		)
		
		# Update optimizer with new learning rate
		for param_group in optimizer.param_groups:
				param_group['lr'] = learning_rate
		
		model.train()
		epoch_loss = 0.0
		optimizer.zero_grad(set_to_none=True)  # Clear gradients at the start of the epoch
		for bidx, (images, tokenized_labels, labels_indices) in enumerate(train_loader):
				# Split the batch into micro-batches
				num_samples = images.size(0)
				micro_batches = []
				for micro_idx in range(0, num_samples, micro_batch_size):
						micro_end = min(micro_idx + micro_batch_size, num_samples)
						micro_images = images[micro_idx:micro_end].to(device, non_blocking=True)
						micro_tokenized_labels = tokenized_labels[micro_idx:micro_end].to(device, non_blocking=True)
						micro_batches.append((micro_images, micro_tokenized_labels))
				# Process each micro-batch
				for micro_idx, (micro_images, micro_tokenized_labels) in enumerate(micro_batches):
						with torch.amp.autocast(device_type=device.type, enabled=True):
								logits_per_image, logits_per_text = model(micro_images, micro_tokenized_labels)
								ground_truth = torch.arange(len(micro_images), dtype=torch.long, device=device)
								loss_img = criterion(logits_per_image, ground_truth)
								loss_txt = criterion(logits_per_text, ground_truth)
								total_loss = 0.5 * (loss_img + loss_txt)
						# Scale the loss to account for accumulation (normalize by accumulation_steps)
						scaled_loss = total_loss / accumulation_steps
						scaler.scale(scaled_loss).backward()
						# Accumulate gradients
						if (micro_idx + 1) % accumulation_steps == 0 or micro_idx == len(micro_batches) - 1:
								torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
								scaler.step(optimizer)
								scaler.update()
								optimizer.zero_grad(set_to_none=True)  # Clear gradients after optimization step
								scheduler.step()
						epoch_loss += total_loss.item() * micro_images.size(0)  # Accumulate loss for reporting
				if bidx % print_every == 0 or bidx + 1 == len(train_loader):
						print(f"Batch [{bidx+1}/{len(train_loader)}] Loss: {total_loss.item():.7f}")
		
		avg_training_loss = epoch_loss / len(train_loader.dataset)  # Normalize by total samples
		training_losses.append(avg_training_loss)
		
		# Evaluate on validation set
		metrics_per_epoch = evaluate_loss_and_accuracy(
				model=model,
				validation_loader=validation_loader,
				criterion=criterion,
				device=device,
				topK_values=top_k_values,
		)
		metrics_for_all_epochs.append(metrics_per_epoch)
		
		# Compute retrieval metrics
		img2txt_metrics, txt2img_metrics = evaluate_retrieval_performance(
				model=model,
				validation_loader=validation_loader,
				device=device,
				topK_values=top_k_values,
		)
		img2txt_metrics_list.append(img2txt_metrics)
		txt2img_metrics_list.append(txt2img_metrics)
		print(
				f'@ Epoch {epoch + 1}:\n'
				f'\t[LOSS] {mode}: {avg_training_loss:.5f} | Valid: {metrics_per_epoch.get("val_loss"):.8f}\n'
				f'\tIn-batch Validation Accuracy [text retrieval per image]: {metrics_per_epoch.get("img2txt_acc")} '
				f'[image retrieval per text]: {metrics_per_epoch.get("txt2img_acc")}'
		)
		# Checkpointing
		current_val_loss = metrics_per_epoch["val_loss"]
		checkpoint = {
				"epoch": epoch,
				"model_state_dict": model.state_dict(),
				"optimizer_state_dict": optimizer.state_dict(),
				"scheduler_state_dict": scheduler.state_dict(),
				"best_val_loss": best_val_loss,
		}
		if current_val_loss < best_val_loss - early_stopping.min_delta:
				print(f"New best model found (loss {current_val_loss:.5f} < {best_val_loss:.5f})")
				best_val_loss = current_val_loss
				checkpoint.update({"best_val_loss": best_val_loss})
				torch.save(checkpoint, mdl_fpth)
				best_img2txt_metrics = img2txt_metrics
				best_txt2img_metrics = txt2img_metrics
		# Early stopping
		if early_stopping.should_stop(current_val_loss, model, epoch):
				if current_phase >= min_phases_before_stopping:
						print(f"Early stopping at epoch {epoch + 1}. Best loss: {early_stopping.get_best_score():.5f}")
						break
				else:
						print(f"Early stopping condition met at epoch {epoch + 1}! but delaying until minimum phases ({min_phases_before_stopping}) are reached. Current phase: {current_phase}")
		print("-" * 140)
print(f"Elapsed_t: {time.time() - train_start_time:.1f} sec".center(170, "-"))
file_base_name = (
		f"{dataset_name}_{mode}_{model_name}_{re.sub('/', '', model_arch)}_"
		f"ep_{len(training_losses)}_init_lr_{initial_learning_rate:.1e}_final_lr_{learning_rate:.1e}_wd_{weight_decay:.1e}_"
		f"bs_{train_loader.batch_size}_dropout_{dropout_val}"
)
plot_paths = {
		"losses": os.path.join(results_dir, f"{file_base_name}_losses.png"),
		"val_acc": os.path.join(results_dir, f"{file_base_name}_top1_accuracy.png"),
		"img2txt_topk": os.path.join(results_dir, f"{file_base_name}_img2txt_topk_accuracy.png"),
		"txt2img_topk": os.path.join(results_dir, f"{file_base_name}_txt2img_topk_accuracy.png"),
		"mrr": os.path.join(results_dir, f"{file_base_name}_mrr.png"),
		"cs": os.path.join(results_dir, f"{file_base_name}_cos_sim.png"),
		"retrieval_per_epoch": os.path.join(results_dir, f"{file_base_name}_retrieval_metrics_per_epoch.png"),
		"retrieval_best": os.path.join(results_dir, f"{file_base_name}_retrieval_metrics_best_model_per_k.png"),
}
plot_loss_accuracy(
		dataset_name=dataset_name,
		train_losses=training_losses,
		val_losses=[metrics["val_loss"] for metrics in metrics_for_all_epochs],
		val_acc_img2txt_list=[metrics["img2txt_acc"] for metrics in metrics_for_all_epochs],
		val_acc_txt2img_list=[metrics["txt2img_acc"] for metrics in metrics_for_all_epochs],
		img2txt_topk_accuracy_list=[metrics["img2txt_topk_acc"] for metrics in metrics_for_all_epochs],
		txt2img_topk_accuracy_list=[metrics["txt2img_topk_acc"] for metrics in metrics_for_all_epochs],
		mean_reciprocal_rank_list=[metrics["mean_reciprocal_rank"] for metrics in metrics_for_all_epochs],
		cosine_similarity_list=[metrics["cosine_similarity"] for metrics in metrics_for_all_epochs],
		losses_file_path=plot_paths["losses"],
		accuracy_file_path=plot_paths["val_acc"],
		img2txt_topk_accuracy_file_path=plot_paths["img2txt_topk"],
		txt2img_topk_accuracy_file_path=plot_paths["txt2img_topk"],
		mean_reciprocal_rank_file_path=plot_paths["mrr"],
		cosine_similarity_file_path=plot_paths["cs"],
)
plot_retrieval_metrics_per_epoch(
		dataset_name=dataset_name,
		image_to_text_metrics_list=img2txt_metrics_list,
		text_to_image_metrics_list=txt2img_metrics_list,
		fname=plot_paths["retrieval_per_epoch"],
)
plot_retrieval_metrics_best_model(
		dataset_name=dataset_name,
		image_to_text_metrics=best_img2txt_metrics,
		text_to_image_metrics=best_txt2img_metrics,
		fname=plot_paths["retrieval_best"],
)

def handle_phase_transition(
	current_phase: int,
	initial_lr: float,
	max_phases: int,
	scheduler,
):

if current_phase >= max_phases - 1:
	# return current_phase, initial_lr * (0.5 ** current_phase)  # Consistent 2x reduction
	return current_phase, initial_lr * 0.1  # Final phase uses 10% of initial LR

new_phase = current_phase + 1
new_lr = initial_lr * (0.8 ** new_phase)  # Gentle 20% reduction per phase

# update schuler max_lr: Preserve scheduler momentum when possible
if isinstance(scheduler, lr_scheduler.OneCycleLR):
	scheduler.max_lr = new_lr
	for param_group in scheduler.optimizer.param_groups:
		param_group['lr'] = new_lr
else:
	scheduler = lr_scheduler.CosineAnnealingLR(
		scheduler.optimizer, 
		T_max=10, 
		eta_min=new_lr*0.1
	)

print(f"\tTransitioning to Phase {new_phase} with new learning rate {new_lr:.1e}")
return new_phase, new_lr



def get_status(
	model: torch.nn.Module,
	phase: int = 0,
	layers_to_unfreeze: list = [],
	cache: dict = None,
	print_report: bool = True,
) -> dict:
# Get layer information with caching
layer_info = count_clip_layers(model, cache=cache)
total_layers = layer_info['counts']['total']

# Layer freezing statistics
frozen_layer_set = set(layers_to_unfreeze)
total_frozen = len(frozen_layer_set & layer_info['all_layers'])
frozen_layer_percent = round((total_frozen / total_layers) * 100, 2) if total_layers > 0 else 0.0
# Prepare statistics
stats = {
		'parameters': {
				'total': total_params,
				'trainable': trainable_params,
				'frozen': frozen_params,
				'trainable_percent': trainable_percent,
				'frozen_percent': frozen_percent,
		},
		'layers': {
				'total': total_layers,
				'frozen': total_frozen,
				'frozen_percent': frozen_layer_percent,
				'categories': {
						k: {
								'total': v,
								'frozen': len(frozen_layer_set & layer_info['categories'][k]),
								'frozen_percent': round(
										(len(frozen_layer_set & layer_info['categories'][k]) / v) * 100, 2
								) if v > 0 else 0.0
						}
						for k, v in layer_info['counts'].items() if k != 'total'
				}
		}
}
# Print formatted report if requested
if print_report:
		print("\n" + "="*80)
		print(f"{model.__class__.__name__} {model.name} Status - Phase {phase}".center(80))
		print("="*80)
		# Parameter table
		param_table = [
				["Total Parameters", f"{stats['parameters']['total']:,}"],
				["Trainable Parameters", f"{stats['parameters']['trainable']:,} ({stats['parameters']['trainable_percent']:.2f}%)"],
				["Frozen Parameters", f"{stats['parameters']['frozen']:,} ({stats['parameters']['frozen_percent']:.2f}%)"]
		]
		print("\nParameter Statistics:")
		print(tabulate.tabulate(param_table, tablefmt="grid"))
		# Layer table
		layer_table = [
				["Total Layers", stats['layers']['total']],
				["Frozen Layers", f"{stats['layers']['frozen']} ({stats['layers']['frozen_percent']:.2f}%)"]
		]
		print("\nLayer Statistics:")
		print(tabulate.tabulate(layer_table, tablefmt="grid"))
		# Category breakdown (dynamic table generation)
		category_table = [
				[
						cat.replace('_', ' ').title(),
						f"{data['frozen']}/{data['total']}",
						f"{data['frozen_percent']:.2f}%"
				]
				for cat, data in stats['layers']['categories'].items()
		]
		print("\nLayer Category Breakdown:")
		print(tabulate.tabulate(category_table, headers=["Category", "Frozen/Total", "% Frozen"], tablefmt="grid"))
		print("\n" + "="*80 + "\n")

return stats


# def get_freeze_schedule(model: torch.nn.Module):
# 	layer_groups = get_layer_groups(model=model)

# 	total_v_layers = len(layer_groups['visual_transformer'])
# 	total_t_layers = len(layer_groups['text_transformer'])
# 	print(f"Total visual layers: {total_v_layers} | 80%: {int(0.8*total_v_layers)} 60%: {int(0.6*total_v_layers)} 40%: {int(0.4*total_v_layers)}")
# 	print(f"Total text layers: {total_t_layers} | 80%: {int(0.8*total_t_layers)} 60%: {int(0.6*total_t_layers)} 40%: {int(0.4*total_t_layers)}")

# 	schedule = [
# 		# Phase 0: Freeze all layers except the projection layers:
# 		layer_groups['visual_frontend'] + layer_groups['visual_transformer'] + layer_groups['text_frontend'] + layer_groups['text_transformer'],
# 		# Phase 1: Freeze 80% of transformer blocks:
# 		layer_groups['visual_frontend'] + layer_groups['visual_transformer'][:int(0.8*total_v_layers)] + layer_groups['text_frontend'] + layer_groups['text_transformer'][:int(0.8*total_t_layers)],
# 		# Phase 2: freeze 60% of transformer blocks:
# 		layer_groups['visual_frontend'] + layer_groups['visual_transformer'][:int(0.6*total_v_layers)] + layer_groups['text_frontend'] + layer_groups['text_transformer'][:int(0.6*total_t_layers)],
# 		# Phase 3: freeze 40% of transformer blocks:
# 		layer_groups['visual_frontend'] + layer_groups['visual_transformer'][:int(0.4*total_v_layers)] + layer_groups['text_frontend'] + layer_groups['text_transformer'][:int(0.4*total_t_layers)],
# 		# Phase 4: freeze only (visual + text) frontends
# 		layer_groups['visual_frontend'] + layer_groups['text_frontend']
# 	]
# 	return schedule


def progressive_freeze_finetune(
	model:torch.nn.Module,
	train_loader:DataLoader,
	validation_loader:DataLoader,
	num_epochs:int,
	nw:int,
	print_every:int,
	learning_rate:float,
	weight_decay:float,
	device:str,
	results_dir:str,
	window_size:int=10,
	patience:int=10,
	min_delta:float=1e-4,
	cumulative_delta:float=5e-3,
	minimum_epochs:int=20,
	TOP_K_VALUES:List[int]=[1, 5, 10, 15, 20],
):

early_stopping = EarlyStopping(
	patience=patience,									# Wait for 10 epochs without improvement before stopping
	min_delta=min_delta,								# Consider an improvement only if the change is greater than 0.0001
	cumulative_delta=cumulative_delta,	# Cumulative improvement over the window should be greater than 0.005
	window_size=window_size,						# Consider the last 10 epochs for cumulative trend
	mode='min',													# Minimize loss
	min_epochs=minimum_epochs,					# Ensure at least 20 epochs of training
	restore_best_weights=True						# Restore model weights to the best epoch
)

try:
	dataset_name = validation_loader.dataset.dataset.__class__.__name__ # CIFAR10, ImageNet, etc.
except:
	dataset_name = validation_loader.dataset.dataset_name # 

os.makedirs(results_dir, exist_ok=True)
mode = inspect.stack()[0].function
model_arch = model.name
model_name = model.__class__.__name__
print(f"{mode} {model_name} {model_arch} « {dataset_name} » {num_epochs} Epoch(s) {device} [x{nw} cores]".center(160, "-"))
if torch.cuda.is_available():
	print(f"{torch.cuda.get_device_name(device)}".center(160, " "))

dropout_val = None
for name, module in model.named_modules():
	# print(f"{name}: {type(module).__name__}")
	if isinstance(module, torch.nn.Dropout):
		# print(f"{name}.p: {module.p}")
		dropout_val = module.p
		break
if dropout_val is None:
	dropout_val = 0.0  # Default to 0.0 if no Dropout layers are found (unlikely in your case)

layer_cache = {}  # Initialize cache for layer counts
freeze_schedule = get_freeze_schedule(
	model=model,
	freeze_percentages=[1.0, 0.8, 0.6, 0.4, 0.0],  # Default percentages
	layer_groups_to_freeze=['visual_frontend', 'visual_transformer', 'text_frontend', 'text_transformer']
)
print(json.dumps(freeze_schedule, indent=2, ensure_ascii=False))

mdl_fpth = os.path.join(
	results_dir,
	f"{dataset_name}_{mode}_{model_name}_{re.sub('/', '', model_arch)}_"
	f"dropout_{dropout_val}_lr_{learning_rate:.1e}_wd_{weight_decay:.1e}.pth"
)

criterion = torch.nn.CrossEntropyLoss()
scaler = torch.amp.GradScaler(
	device=device,
	init_scale=2**16,
	growth_factor=2.0,
	backoff_factor=0.5,
	growth_interval=2000,
)
training_losses = []
img2txt_metrics_list = []
txt2img_metrics_list = []
metrics_for_all_epochs = []
train_start_time = time.time()
best_val_loss = float('inf')
best_img2txt_metrics = None
best_txt2img_metrics = None
current_phase = 0
plateau_threshold = min_delta # ensure parameter consistency
initial_learning_rate = learning_rate # Store the initial value

for epoch in range(num_epochs):
	torch.cuda.empty_cache()  # Free up GPU memory
	print(f"Epoch [{epoch+1}/{num_epochs}]")
	# Adaptive Progressive Layer Freezing Schedule:
	if epoch > 1: # 2 epochs at least needed to compare
		should_transition = should_transition_phase(
			losses=[metrics["val_loss"] for metrics in metrics_for_all_epochs],
			th=plateau_threshold,
			window=window_size,
		)
		if should_transition:
			print(f"Plateau detected @ Epoch: {epoch+1} Transitioning from phase: {current_phase} to next phase.")
			current_phase, learning_rate = handle_phase_transition(
				current_phase=current_phase,
				initial_lr=initial_learning_rate,
				max_phases=len(freeze_schedule)
			)
	# Freeze layers based on the current phase
	freeze_layers(
		model=model, 
		strategy=freeze_schedule,
		phase=current_phase,
	)
	optimizer = AdamW(
		params=filter(lambda p: p.requires_grad, model.parameters()),
		lr=learning_rate, # potentially update learning rate based on phase
		betas=(0.9, 0.98),
		eps=1e-8,
		weight_decay=weight_decay,
	)
	scheduler = lr_scheduler.OneCycleLR(
		optimizer=optimizer,
		max_lr=learning_rate,
		steps_per_epoch=len(train_loader),
		epochs=num_epochs - epoch, # Adjust for remaining epochs
		pct_start=0.1,
		anneal_strategy='cos',
	)
	epoch_loss = 0.0
	for bidx, (images, tokenized_labels, labels_indices) in enumerate(train_loader):
		optimizer.zero_grad() # Clear gradients from previous batch
		images = images.to(device, non_blocking=True)
		tokenized_labels = tokenized_labels.to(device, non_blocking=True)

		with torch.amp.autocast(device_type=device.type, enabled=True): # # Automatic Mixed Precision (AMP) backpropagation:
			logits_per_image, logits_per_text = model(images, tokenized_labels) # torch.Size([batch_size, batch_size]) torch.Size([batch_size, batch_size])
			ground_truth = torch.arange(start=0, end=len(images), dtype=torch.long, device=device)
			loss_img = criterion(logits_per_image, ground_truth)
			loss_txt = criterion(logits_per_text, ground_truth)
			total_loss = 0.5 * (loss_img + loss_txt)
		scaler.scale(total_loss).backward()
		torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0) # stabilize training if exploding gradients
		scaler.step(optimizer)
		scaler.update()
		scheduler.step() # Update learning rate
		if bidx%print_every==0 or bidx+1==len(train_loader):
			print(
				f"\t\tBatch [{bidx+1}/{len(train_loader)}] "
				f"Loss: {total_loss.item():.7f}",
			)
		epoch_loss += total_loss.item()

	avg_training_loss = epoch_loss / len(train_loader)
	training_losses.append(avg_training_loss)

	metrics_per_epoch = evaluate_loss_and_accuracy(
		model=model,
		validation_loader=validation_loader,
		criterion=criterion,
		device=device,
		topK_values=TOP_K_VALUES,
	)
	metrics_for_all_epochs.append(metrics_per_epoch)
	print(
		f'@ Epoch {epoch + 1}:\n'
		f'\t[LOSS] {mode}: {avg_training_loss:.5f} | Valid: {metrics_per_epoch.get("val_loss"):.8f}\n'
		f'\tIn-batch Validation Accuracy [text retrieval per image]: {metrics_per_epoch.get("img2txt_acc")} '
		f'[image retrieval per text]: {metrics_per_epoch.get("txt2img_acc")}'
	)

	# Compute retrieval-based metrics
	img2txt_metrics, txt2img_metrics = evaluate_retrieval_performance(
		model=model,
		validation_loader=validation_loader,
		device=device,
		topK_values=TOP_K_VALUES,
	)
	img2txt_metrics_list.append(img2txt_metrics)
	txt2img_metrics_list.append(txt2img_metrics)

	# Early stopping
	current_val_loss = metrics_per_epoch["val_loss"]
	checkpoint = {
		"epoch": epoch,
		"model_state_dict": model.state_dict(),
		"optimizer_state_dict": optimizer.state_dict(),
		"scheduler_state_dict": scheduler.state_dict(),
		"best_val_loss": best_val_loss,
	}

	if current_val_loss < best_val_loss - early_stopping.min_delta:
		print(f"New best model found (loss {current_val_loss:.5f} < {best_val_loss:.5f})")
		best_val_loss = current_val_loss
		checkpoint.update({"best_val_loss": best_val_loss})
		torch.save(checkpoint, mdl_fpth)
		best_img2txt_metrics = img2txt_metrics
		best_txt2img_metrics = txt2img_metrics

	if early_stopping.should_stop(current_val_loss, model, epoch):
		print(f"\nEarly stopping at epoch {epoch + 1}. Best loss: {early_stopping.get_best_score():.5f}")
		final_metrics = evaluate_loss_and_accuracy(
			model=model,
			validation_loader=validation_loader,
			criterion=criterion,
			device=device,
			topK_values=TOP_K_VALUES,
		)

		final_img2txt, final_txt2img = evaluate_retrieval_performance(
			model=model,
			validation_loader=validation_loader,
			device=device,
			topK_values=TOP_K_VALUES,
		)

		metrics_per_epoch = final_metrics
		img2txt_metrics = final_img2txt
		txt2img_metrics = final_txt2img

		if final_metrics["val_loss"] < best_val_loss:
			best_val_loss = final_metrics["val_loss"]
			checkpoint.update({"best_val_loss": best_val_loss})
			best_img2txt_metrics = final_img2txt
			best_txt2img_metrics = final_txt2img
			torch.save(checkpoint, mdl_fpth)
		break
	print("-" * 170)
print(f"Elapsed_t: {time.time() - train_start_time:.1f} sec".center(150, "-"))

file_base_name = (
	f"{dataset_name}_{mode}_{re.sub('/', '', model_arch)}_"
	f"ep_{len(training_losses)}_lr_{learning_rate:.1e}_"
	f"wd_{weight_decay:.1e}_bs_{train_loader.batch_size}_do_{dropout_val}"
)

losses_fpth = os.path.join(results_dir, f"{file_base_name}_losses.png")
val_acc_fpth = os.path.join(results_dir, f"{file_base_name}_top1_accuracy.png")
img2txt_topk_accuracy_fpth = os.path.join(results_dir, f"{file_base_name}_img2txt_topk_accuracy.png")
txt2img_topk_accuracy_fpth = os.path.join(results_dir, f"{file_base_name}_txt2img_topk_accuracy.png")
mrr_fpth = os.path.join(results_dir, f"{file_base_name}_mrr.png")
cs_fpth = os.path.join(results_dir, f"{file_base_name}_cos_sim.png")	

plot_loss_accuracy(
	dataset_name=dataset_name,
	train_losses=training_losses,
	val_losses=[metrics["val_loss"] for metrics in metrics_for_all_epochs],
	val_acc_img2txt_list=[metrics["img2txt_acc"] for metrics in metrics_for_all_epochs],
	val_acc_txt2img_list=[metrics["txt2img_acc"] for metrics in metrics_for_all_epochs],
	img2txt_topk_accuracy_list=[metrics["img2txt_topk_acc"] for metrics in metrics_for_all_epochs],
	txt2img_topk_accuracy_list=[metrics["txt2img_topk_acc"] for metrics in metrics_for_all_epochs],
	mean_reciprocal_rank_list=[metrics["mean_reciprocal_rank"] for metrics in metrics_for_all_epochs],
	cosine_similarity_list=[metrics["cosine_similarity"] for metrics in metrics_for_all_epochs],
	losses_file_path=losses_fpth,
	accuracy_file_path=val_acc_fpth,
	img2txt_topk_accuracy_file_path=img2txt_topk_accuracy_fpth,
	txt2img_topk_accuracy_file_path=txt2img_topk_accuracy_fpth,
	mean_reciprocal_rank_file_path=mrr_fpth,
	cosine_similarity_file_path=cs_fpth,
)

retrieval_metrics_fpth = os.path.join(results_dir, f"{file_base_name}_retrieval_metrics_per_epoch.png")
plot_retrieval_metrics_per_epoch(
	dataset_name=dataset_name,
	image_to_text_metrics_list=img2txt_metrics_list,
	text_to_image_metrics_list=txt2img_metrics_list,
	fname=retrieval_metrics_fpth,
)

retrieval_metrics_best_model_fpth = os.path.join(results_dir, f"{file_base_name}_retrieval_metrics_best_model_per_k.png")
plot_retrieval_metrics_best_model(
	dataset_name=dataset_name,
	image_to_text_metrics=best_img2txt_metrics,
	text_to_image_metrics=best_txt2img_metrics,
	fname=retrieval_metrics_best_model_fpth,
)


def count_clip_layers(model: torch.nn.Module) -> dict:
	"""
	Accurately counts and categorizes CLIP model layers for all architectures
	Returns layer categories and total count
	"""
	layer_categories = defaultdict(set)
	for name, _ in model.named_parameters():
			parts = name.split('.')
			parent_layer = '.'.join(parts[:-1])  # Get parent module
			
			# Visual components
			if 'visual' in parts:
					if 'transformer' in parts:
							# ViT models: group by transformer block
							idx = parts.index('transformer') + 2
							base = '.'.join(parts[:idx])
							layer_categories['Visual Transformer'].add(base)
					elif 'layer' in parts:
							# ResNet models: group by CNN layer block
							idx = parts.index('layer') + 2
							base = '.'.join(parts[:idx])
							layer_categories['Visual CNN'].add(base)
					elif any(x in parts for x in ['conv1', 'class_embedding', 'positional_embedding']):
							layer_categories['Visual Frontend'].add(parent_layer)
					elif any(x in parts for x in ['proj', 'ln_post']):
							layer_categories['Visual Projection'].add(parent_layer)
					else:
							layer_categories['Visual Other'].add(parent_layer)
			
			# Text components
			elif 'text' in parts or 'token_embedding' in name:
					if 'transformer' in parts:
							idx = parts.index('transformer') + 2
							base = '.'.join(parts[:idx])
							layer_categories['Text Transformer'].add(base)
					elif any(x in parts for x in ['token_embedding', 'positional_embedding']):
							layer_categories['Text Frontend'].add(parent_layer)
					elif 'text_projection' in parts:
							layer_categories['Text Projection'].add(parent_layer)
					else:
							layer_categories['Text Other'].add(parent_layer)
			
			# Other components
			else:
					layer_categories['Other'].add(parent_layer)
	# Convert to counts and add metadata
	counts = {k: len(v) for k, v in layer_categories.items()}
	counts['total'] = sum(counts.values())
	return {
			'categories': layer_categories,
			'counts': counts,
			'all_layers': {layer for v in layer_categories.values() for layer in v}
	}

def get_status(
		model: torch.nn.Module,
		phase: int = 0,
		layers_to_freeze: list = [],
	):
	"""
	Comprehensive model status reporting with architecture-aware statistics
	"""
	# Get layer information
	layer_info = count_clip_layers(model)
	total_layers = layer_info['counts']['total']
	
	# Parameter statistics
	trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
	frozen_params = sum(p.numel() for p in model.parameters() if not p.requires_grad)
	total_params = sum(p.numel() for p in model.parameters()) # trainable_params + frozen_params
	trainable_percent = (trainable_params / total_params) * 100
	frozen_percent = (frozen_params / total_params) * 100

	# Layer freezing statistics
	frozen_layer_set = set(layers_to_freeze)
	total_frozen = len(frozen_layer_set & layer_info['all_layers'])
	
	# Prepare statistics
	stats = {
			'parameters': {
					'total': total_params,
					'trainable': trainable_params,
					'frozen': frozen_params,
					'trainable_percent': trainable_percent,
					'frozen_percent': frozen_percent,
			},
			'layers': {
					'total': total_layers,
					'frozen': total_frozen,
					'frozen_percent': (total_frozen / total_layers) * 100 if total_layers > 0 else 0,
					'categories': {
							k: {
									'total': v,
									'frozen': len(frozen_layer_set & layer_info['categories'][k])
							} 
							for k, v in layer_info['counts'].items() if k != 'total'
					}
			}
	}
	# Print formatted report
	print("\n" + "="*80)
	print(f"{model.__class__.__name__} {model.name} Status - Phase {phase}".center(80))
	print("="*80)
	
	# Parameter table
	param_table = [
		["Total Parameters", f"{stats['parameters']['total']:,}"],
		["Trainable Parameters", f"{stats['parameters']['trainable']:,} ({stats['parameters']['trainable_percent']:.2f}%)"],
		["Frozen Parameters", f"{stats['parameters']['frozen']:,} ({stats['parameters']['frozen_percent']:.2f}%)"]
	]
	print("\nParameter Statistics:")
	print(tabulate.tabulate(param_table, tablefmt="grid"))
	
	# Layer table
	layer_table = [
			["Total Layers", stats['layers']['total']],
			["Frozen Layers", f"{stats['layers']['frozen']} ({stats['layers']['frozen_percent']:.1f}%)"]
	]
	print("\nLayer Statistics:")
	print(tabulate.tabulate(layer_table, tablefmt="grid"))
	
	# Category breakdown
	category_table = []
	for cat, data in stats['layers']['categories'].items():
		category_table.append([
			cat.replace('_', ' ').title(),
			f"{data['frozen']}/{data['total']}",
			f"{(data['frozen']/data['total'])*100:.1f}%" if data['total'] > 0 else "0.0%"
		])
	
	print("\nLayer Category Breakdown:")
	print(tabulate.tabulate(category_table, headers=["Category", "Frozen/Total", "% Frozen"], tablefmt="grid"))
	print("\n" + "="*80 + "\n")
	return stats

# def finetune(
# 		model:torch.nn.Module,
# 		train_loader:DataLoader,
# 		validation_loader:DataLoader,
# 		num_epochs:int,
# 		nw:int,
# 		print_every:int,
# 		learning_rate:float,
# 		weight_decay:float,
# 		device:str,
# 		results_dir:str,
# 		window_size:int=10,
# 		patience:int=10,
# 		min_delta:float=1e-4,
# 		cumulative_delta:float=5e-3,
# 		minimum_epochs:int=20,
# 		TOP_K_VALUES:List[int]=[1, 5, 10, 15, 20],
# 	):
# 	early_stopping = EarlyStopping(
# 		patience=patience,									# Wait for 10 epochs without improvement before stopping
# 		min_delta=min_delta,								# Consider an improvement only if the change is greater than 0.0001
# 		cumulative_delta=cumulative_delta,	# Cumulative improvement over the window should be greater than 0.005
# 		window_size=window_size,						# Consider the last 10 epochs for cumulative trend
# 		mode='min',													# Minimize loss
# 		min_epochs=minimum_epochs,					# Ensure at least 20 epochs of training
# 		restore_best_weights=True						# Restore model weights to the best epoch
# 	)
# 	try:
# 		dataset_name = validation_loader.dataset.dataset.__class__.__name__ # CIFAR10, ImageNet, etc.
# 	except AttributeError as e:
# 		dataset_name = validation_loader.dataset.dataset_name # 
# 	os.makedirs(results_dir, exist_ok=True)
# 	mode = finetune.__name__
# 	model_arch = model.name
# 	model_name = model.__class__.__name__
# 	print(f"{mode} {model_name} {model_arch} « {dataset_name} » {num_epochs} Epoch(s) | {type(device)} {device} [x{nw} cores]".center(160, "-"))
# 	if torch.cuda.is_available():
# 		print(f"{torch.cuda.get_device_name(device)}".center(160, " "))

# 	dropout_val = None
# 	for name, module in model.named_modules():
# 		# print(f"{name}: {type(module).__name__}")
# 		if isinstance(module, torch.nn.Dropout):
# 			# print(f"{name}.p: {module.p}")
# 			dropout_val = module.p
# 			break
# 	if dropout_val is None:
# 		dropout_val = 0.0  # Default to 0.0 if no Dropout layers are found (unlikely in your case)


# def evaluate_retrieval_performance(
# 	model: torch.nn.Module,
# 	validation_loader: DataLoader,
# 	device: str="cuda:0",
# 	topK_values: List=[1, 3, 5],
# 	):
# 	dataset_name = validation_loader.name
# 	model_name = model.__class__.__name__
# 	model_arch = model.name
# 	print(f">> Evaluating {model_name} - {model_arch} Retrieval Performance [{dataset_name}]: {topK_values}...")
# 	model.eval() # dropout is disabled, ensuring deterministic outputs

# 	image_embeddings = []
# 	image_labels = []

# 	try:
# 		class_names = validation_loader.dataset.dataset.classes
# 	except:
# 		class_names = validation_loader.dataset.unique_labels
# 	n_classes = len(class_names)
# 	# print(f"{n_classes} Class [Validation]:\n{class_names}")
# 	with torch.no_grad():
# 		text_inputs = clip.tokenize(texts=class_names).to(device, non_blocking=True)
# 		class_text_embeddings = model.encode_text(text_inputs)
# 		class_text_embeddings = class_text_embeddings / class_text_embeddings.norm(dim=-1, keepdim=True)
		
# 		for bidx, (images, _, class_indices) in enumerate(validation_loader):
# 			images = images.to(device, non_blocking=True)
# 			class_indices = class_indices.to(device, non_blocking=True)
# 			# print("Sample class indices:", class_indices[:10].cpu().numpy())
# 			# print("Corresponding class names:", [class_names[i] for i in class_indices[:10].cpu().numpy()])
# 			image_embeds = model.encode_image(images)
# 			image_embeds = image_embeds / image_embeds.norm(dim=-1, keepdim=True)
			
# 			image_embeddings.append(image_embeds.cpu().numpy())
# 			image_labels.extend(class_indices.cpu().numpy())

# 	# Aggregate and normalize embeddings
# 	image_embeddings = np.concatenate(image_embeddings, axis=0)
# 	image_labels = np.array(image_labels)
# 	class_text_embeddings = class_text_embeddings.cpu().numpy()
	
# 	# Compute similarity matrix
# 	similarity_matrix = image_embeddings @ class_text_embeddings.T
# 	# logit_scale = model.logit_scale.exp().detach().cpu().numpy()  # Detach before converting to NumPy
# 	# print(logit_scale, type(logit_scale), logit_scale.shape, logit_scale.dtype)
# 	# # similarity_matrix = logit_scale * (image_embeddings @ class_text_embeddings.T)
# 	print("Similarity matrix stats:")
# 	print(
# 		type(similarity_matrix),
# 		similarity_matrix.shape,
# 		similarity_matrix.dtype,
# 		similarity_matrix.min(),
# 		similarity_matrix.max(),
# 		similarity_matrix.mean(),
# 		similarity_matrix.std(),
# 	)
# 	print(similarity_matrix[:10, :10]) # ensure values are reasonable (e.g., -1 to 1).

# 	image_to_text_metrics = get_retrieval_metrics(
# 		similarity_matrix=similarity_matrix,
# 		query_labels=image_labels,
# 		candidate_labels=np.arange(n_classes),
# 		topK_values=topK_values,
# 		mode="Image-to-Text",
# 		class_counts=None,  # No class counts for Image-to-Text
# 		max_k=n_classes,  # Pass max_k for Image-to-Text to limit K to the number of classes
# 	)
	
# 	text_to_image_metrics = get_retrieval_metrics(
# 		similarity_matrix=class_text_embeddings @ image_embeddings.T,
# 		query_labels=np.arange(n_classes),
# 		candidate_labels=image_labels,
# 		topK_values=topK_values,
# 		mode="Text-to-Image",
# 		class_counts=np.bincount(image_labels), # Count number of occurrences of each value in array of non-negative ints.
# 		max_k=None,  # No limit on K for Text-to-Image
# 	)

# 	return image_to_text_metrics, text_to_image_metrics

# def get_retrieval_metrics(
# 	similarity_matrix: np.ndarray,
# 	query_labels: np.ndarray,
# 	candidate_labels: np.ndarray,
# 	topK_values: List[int] = [1, 3, 5],
# 	mode: str ="Image-to-Text",
# 	class_counts: np.ndarray = None,
# 	max_k: int = None,  # New parameter to limit K values (None for no limit)
# 	):
# 	num_queries, num_candidates = similarity_matrix.shape
# 	assert num_queries == len(query_labels), "Number of queries must match labels"
	
# 	num_classes = len(np.unique(candidate_labels)) # unique values in candidate_labels
# 	if max_k is not None:
# 		valid_K_values = [K for K in topK_values if K <= max_k]
# 	else:
# 		valid_K_values = topK_values # No limit on K values

# 	if len(valid_K_values) < len(topK_values):
# 		print(f"<!> Warning: K values: ({set(topK_values) - set(valid_K_values)}) exceed the number of classes ({num_classes}). => ignored!")
	
# 	metrics = {
# 		"mP": {},
# 		"mAP": {},
# 		"Recall": {},
# 	}
	
# 	for K in valid_K_values:
# 		top_k_indices = np.argsort(-similarity_matrix, axis=1)[:, :K]
		
# 		precision, recall, ap = [], [], []
# 		for i in range(num_queries):
# 			true_label = query_labels[i]
# 			retrieved_labels = candidate_labels[top_k_indices[i]]
# 			correct = np.sum(retrieved_labels == true_label)
			
# 			# 1. Precision @ K
# 			precision.append(correct / K)
			
# 			# 2. Compute Recall@K with division by zero protection
# 			if mode == "Image-to-Text":
# 				relevant_count = 1  # Single relevant item per query [single label per image]
# 			else:
# 				relevant_count = class_counts[true_label] if class_counts is not None else 0
					
# 			if relevant_count == 0:
# 				recall.append(0.0)
# 			else:
# 				recall.append(correct / relevant_count)

# 			# 3. Compute AP@K with proper normalization
# 			relevant_positions = np.where(retrieved_labels == true_label)[0]
# 			p_at = []
# 			cumulative_correct = 0

# 			for pos in relevant_positions:
# 				if pos < K:  # Only consider positions within top-K
# 					cumulative_correct += 1
# 					precision_at_rank = cumulative_correct / (pos + 1)  # pos is 0-based
# 					p_at.append(precision_at_rank)

# 			# Determine normalization factor
# 			if mode == "Image-to-Text":
# 				R = 1  # Always 1 relevant item for image-to-text
# 			else:
# 				R = class_counts[true_label] if class_counts is not None else 0
					
# 			# Handle queries with no relevant items
# 			if R == 0:
# 				ap.append(0.0)
# 				continue
					
# 			if len(p_at) == 0:
# 				ap.append(0.0)
# 			else:
# 				ap.append(sum(p_at) / min(R, K)) # Normalize by min(R, K)

# 		# Store metrics for this K
# 		metrics["mP"][str(K)] = np.mean(precision)
# 		metrics["mAP"][str(K)] = np.mean(ap)
# 		metrics["Recall"][str(K)] = np.mean(recall)
	
# 	return metrics


print(f"PyTorch seed: {torch.initial_seed()} NumPy seed: {np.random.get_state()[1][0]}")
if torch.cuda.is_available():
	print("PyTorch CUDA seed: ", torch.cuda.initial_seed())
print(f"PyTorch random number: {torch.randn(1)}) NumPy random number: {np.random.rand(1)}")


class IMAGE_TEXT_DATASET(Dataset):
	def __init__(self, dataset):
		self.dataset = dataset
		self.tokenized_labels = clip.tokenize(texts=[dataset.classes[lbl_idx] for i, (img, lbl_idx) in enumerate(self.dataset)])

	def __getitem__(self, index):
		img = self.dataset[index][0]
		tokenized_lbl = self.tokenized_labels[index]
		return img, tokenized_lbl

	def __len__(self):
		return len(self.dataset)

	def __repr__(self):
		return f"IMAGE_TEXT_DATASET\n{self.dataset}\nlabels={self.tokenized_labels.shape}"


def get_text_to_image_linear_probe_accuracy(
	train_dataset,
	val_dataset,
	model,
	preprocess,
	device: str = "cuda:0",
	batch_size: int = 64,
	seed: int = 42
	):
	"""
	Compute Linear Probe Accuracy for Text-to-Image retrieval.
	:param train_dataset: Training dataset.
	:param val_dataset: Validation dataset.
	:param model: CLIP model.
	:param preprocess: Preprocessing for images.
	:param device: Device to run computations on.
	:param batch_size: Batch size for processing images.
	:param seed: Random seed for reproducibility.
	:return: Linear Probe Accuracy.
	"""
	print(f"Text-to-Image Linear Probe Accuracy".center(160, " "))
	
	# Extract text features from labels
	def get_text_features(dataset):
			labels = sorted(list(set(dataset["label"].tolist())))
			text_inputs = clip.tokenize(labels).to(device)
			with torch.no_grad():
					text_features = model.encode_text(text_inputs)
			text_features /= text_features.norm(dim=-1, keepdim=True)
			return text_features.cpu().numpy(), labels
	
	train_features, train_labels = get_text_features(train_dataset)
	val_features, val_labels = get_text_features(val_dataset)
	print(f"Training features[{type(train_features)}]: {train_features.shape}")
	print(f"Validation features[{type(val_features)}]: {val_features.shape}")
	# Label mappings
	label_dict = {lbl: idx for idx, lbl in enumerate(train_labels)}
	train_labels_int = [label_dict[lbl] for lbl in train_dataset["label"].tolist()]
	val_labels_int = [label_dict[lbl] for lbl in val_dataset["label"].tolist()]
	print(f"Training labels[{type(train_labels_int)}]: {len(train_labels_int)}")
	print(f"Validation labels[{type(val_labels_int)}]: {len(val_labels_int)}")
	# Train logistic regression
	classifier = LogisticRegression(
			random_state=seed,
			C=0.316,
			max_iter=1000,
			tol=1e-4,
			verbose=1,
			solver='saga',
			n_jobs=-1
	)
	classifier.fit(train_features, train_labels_int)
	
	# Evaluate
	val_features = clip.tokenize(val_labels).to(device)
	with torch.no_grad():
			val_features = model.encode_text(val_features).cpu().numpy()
	predictions = classifier.predict(val_features)
	
	return np.mean(predictions == val_labels_int)

def get_text_to_image_zero_shot_accuracy(
		dataset,
		model,
		preprocess,
		K: int = 5,
		device: str = "cuda:0",
		batch_size: int = 64,
		image_features_file: str = "validation_image_features.gz"
	):
		"""
		Compute Zero Shot Accuracy for Text-to-Image retrieval.
		:param dataset: Validation dataset with image paths and labels.
		:param model: CLIP model.
		:param preprocess: Preprocessing for images.
		:param K: Number of top predictions to consider.
		:param device: Device to run computations on.
		:param batch_size: Batch size for processing images.
		:param image_features_file: Path to precomputed image features.
		:return: Zero Shot Accuracy.
		"""
		print(f"Text-to-Image Zero Shot Accuracy (K={K})".center(160, " "))
		# Create label-to-integer mapping
		label_dict = {label: label_int for label, label_int in zip(dataset["label"], dataset["label_int"])}
		# Load or compute image features
		if not os.path.exists(image_features_file):
				image_features = []
				for i in range(0, len(dataset["img_path"]), batch_size):
						batch_paths = dataset["img_path"][i:i+batch_size]
						batch_tensors = torch.stack([preprocess(Image.open(path)).to(device) for path in batch_paths])
						with torch.no_grad():
								batch_features = model.encode_image(batch_tensors)
								batch_features /= batch_features.norm(dim=-1, keepdim=True)
						image_features.extend(batch_features.cpu().numpy())
				image_features = np.array(image_features)
				np.save(image_features_file, image_features)
		else:
				image_features = np.load(image_features_file)
		
		# Get unique labels to use as text queries
		labels = sorted(list(set(dataset["label"].tolist())))
		text_inputs = clip.tokenize(labels).to(device)
		
		# Compute text features for these labels
		with torch.no_grad():
				text_features = model.encode_text(text_inputs)
		text_features /= text_features.norm(dim=-1, keepdim=True)
		text_features = text_features.cpu().numpy()
		
		# Normalize image features
		image_features = image_features / np.linalg.norm(image_features, axis=1, keepdims=True)
		
		# Compute similarities and retrieve top-K images
		similarities = text_features @ image_features.T  # (num_labels, num_images)
		top_k_indices = np.argsort(-similarities, axis=-1)[:, :K]
		
		# Calculate accuracy: Check if any of the top-K images match the ground-truth label
		ground_truth = np.array(dataset["label_int"].tolist())
		accuracies = []
		for label_idx, label in enumerate(labels):
				true_indices = np.where(ground_truth == label_dict[label])[0]
				retrieved_indices = top_k_indices[label_idx]
				count = len(set(retrieved_indices) & set(true_indices))
				accuracies.append(count > 0)
		zero_shot_accuracy = np.mean(accuracies)
		print(f"Top-{K} Zero-Shot Accuracy: {zero_shot_accuracy:.3f}")
		return zero_shot_accuracy


prec_at_k = []
recall_at_k = []
for i, label_features in enumerate(tokenized_labels_features):
	sim = (100.0 * label_features @ all_image_features.T).softmax(dim=-1) # similarities between query and all images
	topk_probs, topk_indices = sim.topk(K, dim=-1)
	topk_pred_labels_idxs = [dataset_labels_int[topk_indices.squeeze().item()]] if K==1 else [dataset_labels_int[idx] for idx in topk_indices.squeeze().cpu().numpy()] # K@1, 5, ...
	relevant_retrieved_images_for_label_i = topk_pred_labels_idxs.count(i)# count number of relevant images (i.e., images with the same label) in top-K retrieved images.
	prec_at_k.append(relevant_retrieved_images_for_label_i/K)
	all_images_with_label_i = [idx for idx, (img, lbl) in enumerate(zip(dataset_images_id, dataset_labels_int)) if lbl == i]
	num_all_images_with_label_i = len(all_images_with_label_i)
	recall_at_k.append(relevant_retrieved_images_for_label_i/num_all_images_with_label_i)
avg_prec_at_k = sum(prec_at_k)/len(labels)
avg_recall_at_k = sum(recall_at_k) / len(labels)
print(f"Precision@{K}: {avg_prec_at_k:.3f} {np.mean(prec_at_k)}")
print(f"Recall@{K}: {avg_recall_at_k} {np.mean(recall_at_k)}")
print(f"Elapsed_t: {time.time()-t0:.3f} sec".center(160, "-"))

############################################################################################################################
# Check for plateau to adapt phases of progressive freezing
# if epoch > 0 and len(validation_losses) > 1:
# 	current_smoothed_loss = smooth_(losses=validation_losses, window=3)
# 	smoothed_val_losses.append(current_smoothed_loss)
# 	if len(smoothed_val_losses) > 1:
# 		loss_diff = smoothed_val_losses[-2] - smoothed_val_losses[-1]
# 		if loss_diff < plateau_threshold:
# 			counter += 1
# 			print(f"Plateau counter: {counter}/{patience_per_phase} (Smoothed loss: {current_smoothed_loss:.6f})")
# 		else:
# 			counter = 0
# 			print(f"No plateau detected. Continuing current phase. (Smoothed loss: {current_smoothed_loss:.6f})")
# 		if counter >= patience_per_phase and current_phase < len(freeze_schedule) - 1:
# 			current_phase += 1
# 			counter = 0
# 			learning_rate = initial_learning_rate * (0.1 ** current_phase) # Reduce learning rate by 10x for each new phase
# 			print(f"Plateau detected. Transitioning to Phase {current_phase} with updated LR: {learning_rate:.1e}")
############################################################################################################################


>> Fine-tuning a pre-trained model using conventional backpropagation:
# logits_per_image: similarity scores between each image embedding and all text embeddings in the batch
# Each row in logits_per_image corresponds to one image in the batch, and each column corresponds to a text description.

# logits_per_text: similarity scores between each text embedding and all image embeddings in the batch

# # Conventional backpropagation:
# logits_per_image, logits_per_text = model(images, labels) # torch.Size([batch_size, batch_size]) torch.Size([batch_size, batch_size])
# ground_truth = torch.arange(start=0, end=len(images), dtype=torch.long, device=device)
# loss_img = criterion(logits_per_image, ground_truth) 
# loss_txt = criterion(logits_per_text, ground_truth)
# total_loss = 0.5 * (loss_img + loss_txt)
# total_loss.backward()
# torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
# optimizer.step() # Update weights

# def evaluate(model, test_loader, criterion, device:str="cuda"):
# 	model.eval()
# 	total_loss = 0
# 	total_correct_text_description_for_each_image = 0
# 	total_correct_image_for_each_text_description = 0
# 	with torch.no_grad():
# 		for batch_idx, (images, labels) in enumerate(test_loader):
# 			images, labels = images.to(device), labels.to(device)
# 			logits_per_image, logits_per_text = model(images, labels) # torch.Size([batch_size, batch_size]) torch.Size([batch_size, batch_size])
# 			_, predicted_idxs_imgs = torch.max(input=logits_per_image, dim=1, keepdim=True)
# 			_, predicted_idxs_txts = torch.max(input=logits_per_text, dim=1, keepdim=True)
# 			correct_text_description_idxs = torch.argmax(labels, dim=1) # indices of correct text descriptions for each image
# 			# Compare predicted indexes with the correct indexes
# 			total_correct_text_description_for_each_image += (predicted_idxs_imgs == correct_text_description_idxs.unsqueeze(1)).sum().item()
# 			total_correct_image_for_each_text_description += (predicted_idxs_txts == correct_text_description_idxs.unsqueeze(1)).sum().item()

# 			# validation loss
# 			ground_truth = torch.arange(start=0, end=len(images), dtype=torch.long, device=device)
# 			loss_img = criterion(logits_per_image, ground_truth) 
# 			loss_txt = criterion(logits_per_text, ground_truth)
# 			valid_loss = 0.5 * (loss_img + loss_txt)
# 			total_loss += valid_loss.item()
# 	avg_loss = total_loss / len(test_loader)
# 	accuracy_text_description_for_each_image = total_correct_text_description_for_each_image / len(test_loader.dataset)
# 	accuracy_text_image_for_each_text_description = total_correct_image_for_each_text_description / len(test_loader.dataset)
# 	return avg_loss, accuracy_text_description_for_each_image, accuracy_text_image_for_each_text_description


more advanced:
def evaluate(model, test_loader, criterion, device="cuda"):
	model.eval()
	total_loss = 0
	correct_text_description = 0
	correct_image_for_text = 0
	total_samples = 0
	with torch.no_grad():
		for bidx, (images, labels) in enumerate(test_loader):
			images, labels = images.to(device), labels.to(device)
			batch_size = images.size(0)
			total_samples += batch_size
			logits_per_image, logits_per_text = model(images, labels) # torch.Size([batch_size, batch_size]) torch.Size([batch_size, batch_size])
			# Predictions
			predicted_text_idxs = torch.argmax(input=logits_per_image, dim=1) # indices of maximum value of all elements in input tensor. torch.Size([batch_size])
			predicted_image_idxs = torch.argmax(input=logits_per_text, dim=1)
			correct_labels = torch.arange(start=0, end=batch_size, dtype=torch.long, device=device) # ground truth labels for each batch item torch.Size([batch_size])
			# Metrics
			correct_text_description += (predicted_text_idxs == correct_labels).sum().item()
			correct_image_for_text += (predicted_image_idxs == correct_labels).sum().item()
			# Validation loss
			loss_img = criterion(logits_per_image, correct_labels)
			loss_txt = criterion(logits_per_text, correct_labels)
			total_loss += 0.5 * (loss_img.item() + loss_txt.item())
	# Compute average loss and accuracies
	avg_loss = total_loss / len(test_loader)
	accuracy_text_description = correct_text_description / total_samples
	accuracy_image_for_text = correct_image_for_text / total_samples
	return avg_loss, accuracy_text_description, accuracy_image_for_text


###################################################################################
# GPU cosine similarity + Average recommendation vector:
def get_customized_cosine_similarity_gpu(spMtx, query_vec, idf_vec, spMtx_norm, exponent:float=1.0, batch_size:int=2048):
		print(f"[GPU Optimized] Customized Cosine Similarity (1 x nUsers={spMtx.shape[0]}) batch_size={batch_size}".center(130, "-"))
		print(
			f"Query: {query_vec.shape} {type(query_vec)} {query_vec.dtype} non_zeros={np.count_nonzero(query_vec)} (ratio={np.count_nonzero(query_vec) / query_vec.size})\n"
			f"spMtx {type(spMtx)} {spMtx.shape} {spMtx.dtype}\n"
			f"spMtxNorm: {type(spMtx_norm)} {spMtx_norm.shape} {spMtx_norm.dtype}\n"
			f"IDF {type(idf_vec)} {idf_vec.shape} {idf_vec.dtype}"
		)
		# Clear memory before starting
		cp.get_default_memory_pool().free_all_blocks()
		torch.cuda.empty_cache()
		
		# Print GPU device information
		device = cp.cuda.Device()
		device_id = device.id
		device_name = cp.cuda.runtime.getDeviceProperties(device_id)['name'].decode('utf-8')
		print(f"GPU: {device_name} ({device_id})")
		print(f"Initial Free GPU Memory: {device.mem_info[0] / 1024 ** 3:.2f} GB / Total GPU Memory: {device.mem_info[1] / 1024 ** 3:.2f} GB")

		st_t = time.time()
		# Convert inputs to CuPy arrays (float32)
		query_vec_squeezed = cp.asarray(query_vec.ravel(), dtype=cp.float32)
		idf_squeezed = cp.asarray(idf_vec.ravel(), dtype=cp.float32)
		spMtx_norm = cp.asarray(spMtx_norm, dtype=cp.float32)

		# Convert sparse matrix to CuPy CSR format
		spMtx_csr = spMtx.tocsr()
		spMtx_gpu = cp.sparse.csr_matrix(
				(cp.asarray(spMtx_csr.data, dtype=cp.float32), cp.asarray(spMtx_csr.indices), cp.asarray(spMtx_csr.indptr)),
				shape=spMtx_csr.shape
		)

		# Compute quInterest and its norm
		quInterest = query_vec_squeezed * idf_squeezed
		quInterestNorm = cp.linalg.norm(quInterest)

		# Get indices of non-zero elements in quInterest
		idx_nonzeros = cp.nonzero(quInterest)[0]
		quInterest_nonZeros = quInterest[idx_nonzeros] / quInterestNorm

		# Normalize user interests
		usrInterestNorm = spMtx_norm + cp.float32(1e-4)

		# Initialize result array
		cs = cp.zeros(spMtx_gpu.shape[0], dtype=cp.float32)

		# Process in batches to avoid memory overflow
		for i in range(0, spMtx_gpu.shape[0], batch_size):
				# Define batch range
				start_idx = i
				end_idx = min(i + batch_size, spMtx_gpu.shape[0])

				# Extract batch from sparse matrix
				spMtx_batch = spMtx_gpu[start_idx:end_idx, :]

				# Extract only the necessary columns from the batch
				spMtx_nonZeros = spMtx_batch[:, idx_nonzeros]

				# Apply IDF and normalize
				spMtx_nonZeros = spMtx_nonZeros.multiply(idf_squeezed[idx_nonzeros])
				spMtx_nonZeros = spMtx_nonZeros.multiply(1 / usrInterestNorm[start_idx:end_idx, None])

				# Apply exponent if necessary
				if exponent != 1.0:
						spMtx_nonZeros.data **= exponent

				# Compute cosine similarity scores for the batch
				cs_batch = spMtx_nonZeros.dot(quInterest_nonZeros)

				# Store batch results
				cs[start_idx:end_idx] = cs_batch

				# Free memory for the batch
				del spMtx_batch, spMtx_nonZeros, cs_batch
				cp.get_default_memory_pool().free_all_blocks()
				torch.cuda.empty_cache() # Clear CUDA cache
				# torch.cuda.synchronize() # Ensure all CUDA operations are complete
				# Print memory usage after each batch
				# print(f"Batch {i // batch_size + 1}: Free GPU Memory: {device.mem_info[0] / 1024 ** 3:.2f} GB")

		print(f"Elapsed_t: {time.time() - st_t:.2f} s {type(cs)} {cs.dtype} {cs.shape}".center(130, " "))
		return cp.asnumpy(cs)  # Convert result back to NumPy for compatibility

def get_customized_recsys_avg_vec_gpu(spMtx, cosine_sim, idf_vec, spMtx_norm, batch_size:int=2048):
		print(f"[GPU optimized] avgRecSys (1 x nTKs={spMtx.shape[1]})".center(130, "-"))
		st_t = time.time()
		
		# Move data to GPU
		idf_squeezed = cp.asarray(idf_vec.ravel(), dtype=cp.float32)
		cosine_sim_gpu = cp.asarray(cosine_sim, dtype=cp.float32)
		spMtx_norm_gpu = cp.asarray(spMtx_norm, dtype=cp.float32)
		
		# Find non-zero cosine similarities
		non_zero_cosines = cp.nonzero(cosine_sim_gpu)[0]
		non_zero_values = cosine_sim_gpu[non_zero_cosines]
		
		print(
				f"spMtx {type(spMtx)} {spMtx.shape} {spMtx.dtype}\n"
				f"spMtxNorm: {type(spMtx_norm)} {spMtx_norm.shape} {spMtx_norm.dtype}\n"
				f"CS {type(cosine_sim)} {cosine_sim.shape} {cosine_sim.dtype} NonZero(s): {len(non_zero_cosines)}\n"
				f"IDF {type(idf_vec)} {idf_vec.shape} {idf_vec.dtype}"
		)
		
		# Convert sparse matrix to CuPy CSR format
		spMtx_csr = spMtx.tocsr()
		spMtx_gpu = cp.sparse.csr_matrix(
				(cp.asarray(spMtx_csr.data, dtype=cp.float32),
				 cp.asarray(spMtx_csr.indices),
				 cp.asarray(spMtx_csr.indptr)),
				shape=spMtx_csr.shape
		)
		
		# Initialize result array on GPU
		avg_rec = cp.zeros(spMtx.shape[1], dtype=cp.float32)
		
		# Process in batches
		for i in range(0, len(non_zero_cosines), batch_size):
				batch_indices = non_zero_cosines[i:i + batch_size]
				batch_values = non_zero_values[i:i + batch_size]
				
				# Extract batch from sparse matrix
				spMtx_batch = spMtx_gpu[batch_indices]
				
				# Apply IDF
				batch_result = spMtx_batch.multiply(idf_squeezed)
				
				# Normalize by user interest norm
				norm_factors = spMtx_norm_gpu[batch_indices] + cp.float32(1e-18)
				batch_result = batch_result.multiply(1.0 / norm_factors[:, None])
				
				# Multiply by cosine similarities
				batch_result = batch_result.multiply(batch_values[:, None])
				
				# Add to running sum
				avg_rec += batch_result.sum(axis=0).ravel()
				
				# Clean up memory
				del batch_result, spMtx_batch
				cp.get_default_memory_pool().free_all_blocks()
		
		# Normalize the result
		avg_rec /= cp.sum(non_zero_values)
		
		# Convert back to CPU
		result = cp.asnumpy(avg_rec)
		
		print(f"Elapsed_t: {time.time()-st_t:.2f} s {type(result)} {result.dtype} {result.shape}".center(130, " "))
		return result


:root {
	--primary-color: #5b37b1;
	--spacing-unit: 8px;
}

body {
	display: flex;
	flex-direction: column;
	height: 100vh;
	max-width: 1200px; /* Ensure max-width for consistency on all screens */
	margin: 0 auto; /* centered layout */
	padding: 0;
	box-sizing: border-box;
}

@keyframes glow {
	from {
		text-shadow: 
			0 0 10px #5827cab0, 
			0 0 20px #ebff78, 
			0 0 40px #edf5c8, 
			0 0 80px #d4df98;
	}
	
	to {
		text-shadow: 
			0 0 10px rgb(50, 180, 180), 
			0 0 30px #81adf0, 
			0 0 50px #c699f0, 
			0 0 50px #dbbacb,
			0 0 90px #e4d2db;
	}
}

.glow {
	color: #6b47c0b0;
	font-weight: bold;
	font-family: 'Poppins', sans-serif;
	text-align: center;
	font-size: 2rem;
	margin-top: 1rem;
	margin-bottom: 1rem;
	animation: glow 0.85s ease-in-out infinite alternate; /* Slows the animation */
}

.navbar {
	display: flex;
	align-items: center;
	justify-content: flex-start;
	background-color: #333;
	padding: 10px 20px;
	border-radius: 0 0 8px 8px;
}

.navbar a {
	text-decoration: none;
	color: white;
	font-size: 1.15rem;
	padding: 12px 20px;
	margin-right: 15px;
	transition: background-color 0.3s ease; /* Smooth transition */
}

.navbar a.home {
	background-color: #5b37b1;
	font-weight: bold;
	border-radius: 4px;
}

.navbar a:hover {
	background-color: #575757;
	color: white;
}

.container {
	text-align: center;
	transition: transform 0.5s ease, width 0.5s ease;
	width: 100%; /* Ensure full width for proper translation */
}

.container.translated {
	transform: translateX(-30%);
	width: 70%;
}

.imageContainer {
	display: flex;
	justify-content: center;
}

.imageContainer img {
	width: 100%; /* Full width, will scale naturally */
	max-width: 200px; /* Prevents images from growing too large */
	height: auto; /* Maintain aspect ratio */
	margin: 10px;
	filter: grayscale(100%);
}

.search-container {
	width: 100%;
	justify-content: center;
	/* background-color: #ffdac1d8; */
	align-items: center;
}

.search-container h2 {
	font-size: 25px;
	font-weight: bold;
	color: #000;
	margin-bottom: 5px;
}

.search-container h3 {
	color: #000;
	margin-bottom: 20px;
}

.search-form {
	justify-content: center;
	position: relative;
	height: 380px;
}

.search-form::before {
	content: "";
	position: absolute;
	top: 0;
	right: 0;
	bottom: 0;
	left: 0;
	background-image: url("https://aptitude-test.com/wp-content/uploads/2023/05/pic.jpg");
	background-size: 64% 100%;
	background-repeat: no-repeat;
	background-position: center top 0px;
	filter: grayscale(0.8);
	z-index: -1;
}

.search-input {
	position: relative;
}

.search-input-field {
	width: 60%; /* Fixed width that works well on different screen sizes */
	height: 25px;
	font-size: 1.35rem;
	padding: 10px;
	font-weight: bold;
	font-family: Georgia, 'Times New Roman', Times, serif;
	border-radius: 8px;
	border: none;
	background-color: #e1e2e2;
	margin-top: 18px;
	caret-color: rgb(26, 250, 201);
}

.search-input-field:focus {
	background-color: #ffffff;
	color: #303030c5;
	border: 2px solid #080808;
}

.help-container {
	width: 32%;
	height: 75%;
	font-size: 16px;
	font-weight: bold;
	position: absolute;
	top: 0;
	right: 0;
	background: transparent url("https://i.pinimg.com/564x/1c/f7/80/1cf7809521b1fc112c8b116ccb1e2a01.jpg") no-repeat scroll center;
	background-size: 180px 50px;
	display: flex;
	justify-content: center;
	align-items: center;
	display: none; /* Initially hidden */
}

.search-input-field:focus + .help-container {
	display: flex;
	justify-content: center;
	align-items: center;
	text-decoration: none;
	z-index: 1;
}

.fold {
	width: 45%;
	height: 300px;
	border-radius: 15px;
	color: #0c0c0cc4;
	position: absolute;
	left: calc(54% + 0px);
	top: calc(80% + 0px);
	text-align: left;
	padding: 10px;
	background: -webkit-linear-gradient(top, #e6e6e6e7, #d1b5fd93);
	font-size: 15px;
	font-family: Cambria, Cochin, Georgia, Times, 'Times New Roman', serif;
	transition: all 0.7s ease;
}

.unfolder { 
	display: none;
}

.toggle-label {
	display: inline-block;
	cursor: pointer;
}

.unfold-icon, .fold-icon {
	color: #7b47db;
	width: 10px;
	display: inline-block;
}

.unfolder ~ .fold {
	display: none;
}

.unfolder ~ label .fold-icon {
	display: none;
}

.unfolder:checked ~ .fold {
	display: block;
}

.unfolder:checked ~ label .fold-icon {
	display: inline-block;
}

.unfolder:checked ~ label .unfold-icon {
	display: none;
}

.button-container {
	display: flex;
	justify-content: center;
	align-items: center;
	gap: 25px;
	margin: 25px;
}

.button-container.vertical {
	flex-direction: column;
}

.btn-nlf-search:hover {
	background-color: rgba(0, 3, 200, 0.8);
	color: #e2e0e0;
	font-weight: bold;
}

.btn-clear:hover {
	background-color: rgba(200, 1, 0, 0.8);
	color: #e2e0e0;
	font-weight: bold;
}

input[type="submit"]:hover {
	background-color: rgba(5, 116, 8, 0.8);
	color: #e2e0e0;
	font-weight: bold;
}

.btn-nlf-search, .btn-clear, input[type="submit"] {
	width: clamp(100px, 10vw, 150px);
	height: 35px;
	font-size: 18px;
	font-weight: normal;
	border-radius: 15px;
	margin: 2px 0;
	transition: all 0.3s ease;
	background-color: rgb(149, 145, 145);
	color:#000;
	border: none;
	outline: none;
	cursor: pointer;
	font-family: 'Times New Roman', Times, serif;
}

#libraryLinkContainer {
	font-size: 22px;
	font-weight: bold;
	color: rgb(1, 10, 250);
	font-family: 'Times New Roman', Times, serif;
}

.blur-background {
	backdrop-filter: invert(80%);
	display: inline-block;
	padding: 10px;
	background-color: #9b9b9bc7;
}

.slider-container {
	margin: 10px;
	text-align: center;
}

#recSysSlider {
	-webkit-appearance: none;
	appearance: none;
	width: 32%;
	height: 10px;
	background: rgb(180, 180, 180);
	outline: none;
	opacity: 0.4;
	-webkit-transition: .4s;
	transition: opacity .4s;
	border-radius: 9px;
}

#recSysSliderLbl {
	font-size: 16px;
	font-family: 'Times New Roman', Times, serif;
	font-style: oblique;
	background-color: #f0ec00;
}

#recSysSlider:hover {
	opacity: 1;
}

#recSysSlider::-webkit-slider-thumb {
	-webkit-appearance: none;
	appearance: none;
	width: 20px;
	height: 20px;
	background: #07880c;
	cursor: pointer;
	border-radius: 50%;
}

#recSysSlider::-moz-range-thumb {
	width: 20px;
	height: 20px;
	background: #4CAF50;
	cursor: pointer;
	border-radius: 50%;
}

.loading-container {
	display: flex;
	flex-direction: column;
	align-items: center;	
}

.spinner-text {
	color: #ffffffe8;
	font-family: 'Times New Roman', Times, serif;
	font-size: 25px;
	font-weight: bold;
	font-style: oblique;
	backdrop-filter: blur(5px);
	background-color: rgba(179, 179, 179, 0.644);
	-webkit-backdrop-filter: blur(5px);
}

.loading-spinner {
	display: none;
}

.loading-spinner:before {
	content: '';
	box-sizing: border-box;
	position: absolute;
	width: 65px;
	height: 65px;
	margin-left: -70px;
	border-radius: 70%;
	border: 5px solid #e0e0e0;
	border-top: 1px solid transparent;
	animation: spin 0.7s linear infinite;
}

@keyframes spin {
	0% { transform: rotate(0deg); }
	100% { transform: rotate(360deg); }
}

.feedback-option, .feedback-label {
	width: 100px; /* Set a fixed width for both columns */
	text-align: center; /* Center-align the content */
	font-weight: bold; /* Make the text bold */
}

/* Recommendation Table CSS layout */
/* ##################################### */
.recommendationsContainer {
	display: flex;
	flex-direction: column;
	align-items: center;
	justify-content: center;
	background-color: #ffffff; /* MUST BE SET TO WHITE*/
}

#recSysIntroContainer {
	color: rgba(1, 20, 14, 0.6);
	font-weight: bold;
	font-size: 22px;
}

#recommendationTable {
	width: 100%; /* Keep the table consistent in width */
	border-collapse: collapse; /* Collapse borders between cells */
	margin: 0 auto;
	font-family: Cambria, Cochin, Georgia, Times, 'Times New Roman', serif;
}

#recommendationTable th {
	background-color: #222222;
	color: white;
	padding: 8px;
	text-align: center;
	position: sticky; /* Make the header sticky */
	top: 0; /* Stick to the top of the container */
	z-index: 2; /* Ensure it stays above other content */
}

#recommendationTable tr {
	font-size: 25px;
	background-color: #bebebebe; /* Light gray background for rows */
}

#recommendationTable tr:nth-child(even) {
	background-color: #747474ab; /* Darker gray for even rows */
}

#recommendationTable td {
	padding: 41px; /* must be padding for adjuctment of text, box and chart*/
	border: 1px solid #dadada; /* Light gray border around cells */
	text-align: left;
}

.rec-link {
	display: inline-block;
	vertical-align: middle;
	text-align: left;
	transition: all 0.3s ease;
}

/* 
#####For any presentations, it should be uncommented!#####
#recommendationResultContainer tr:hover .rec-link {
	font-size: 1.15em;
	line-height: 2.8;
	background-color: rgba(223, 223, 223, 0.93);
	color: #001cb9;
	padding: 1px;
	border-radius: 5px;
	position: relative;
	z-index: 1;
}

#recommendationResultContainer tr:hover .rec-link::before {
	content: "";
	position: absolute;
	top: 0;
	left: 0;
	right: 0;
	bottom: 0;
	background: rgba(180, 180, 180, 0.815);
	filter: blur(8px);
	z-index: -1;
	border-radius: 8px;
}

#recommendationResultContainer tr:hover {
	background-color: inherit;
} 
#####For any presentations, it should be uncommented!#####
*/

tbody tr {
	position: relative; /* table row position is relative */
}

td:first-child {
	position: relative;
	padding-right: 50px;
	text-align: left;
}

.pie-chart-container {
	display: inline-block;
	width: 90px;
	height: 90px;
	position: absolute;
	top: 50%;
	transform: translateY(-50%);
	right: 120px; /* Position it to the left of the circular box */
}

.pieChart {
	width: 100%;
	height: 100%;
}

.pieSegment {
	transition: transform 0.2s;
	transform-origin: center;
	/* stroke: black;
	stroke-width: 1px; */
}

.pieSegment:hover {
	transform: scale(1.02);
	filter: brightness(1.09);
	/* stroke-width: 2px; */
}

#recommendationResultContainer tr:hover .pie-chart-container {
	transform: translateY(-50%) scale(1.6);
	transition: transform 0.3s ease-in-out;
}

.pie-chart-legend-container {
	display: flex;
	align-items: center;
	justify-content: center;
	margin-top: 10px;
	color: #383838;
	/* font-style: oblique; */
}

.legend-container {
	display: flex;
	justify-content: center;
}

.legend-item {
	display: flex;
	align-items: center;
	margin: 0 15px;
}

.legend-color {
	width: 25px;
	height: 25px;
	border-radius: 50%;
	margin-right: 5px;
}

.legend-text {
	color: #e9e9e9;
	font-weight: bold;
	font-size: 17px;
}


/* Responsive scaling based on screen size using media queries */
@media screen and (max-width: 768px) {
	.button-container.vertical {
			right: -100px;
			top: 40%;
	}

	/* .button-container {
		gap: 15px;
	} */

	.btn-nlf-search, .btn-clear, input[type="submit"] {
			width: 100px;
			font-size: 14px;
	}
}

@media screen and (max-width: 480px) {
	.button-container.vertical {
			right: -80px;
			top: 30%;
	}
	
	.btn-nlf-search, .btn-clear, input[type="submit"] {
			width: 80px;
			font-size: 12px;
	}
}




/* Responsive scaling based on screen size using media queries */
@media screen and (max-width: 1200px) {
	.body {
		max-width: 100%;
		padding: 0 15px; /* Add padding for smaller screens */
	}
}

@media screen and (max-width: 768px) {
	.navbar a {
		font-size: 1.6rem;
	}


	/* .btn-nlf-search, .btn-clear, input[type="submit"] {
		width: 120px;
		height: 35px;
		font-size: 1rem;
		transition: all 0.3s ease;
	} */

	.pie-chart-container {
		width: 60px;
		height: 60px;
		right: 50px;
	}
}

@media screen and (max-width: 480px) {
	.search-input-field {
		width: 80%; /* Expand the input for smaller screens */
	}

	.pie-chart-container {
		width: 50px;
		height: 50px;
		right: 30px;
	}
}

.circular-box {
	display: inline-block;
	width: 75px;
	height: 40px;
	line-height: 40px;
	border-radius: 8%;
	background-color: #021064;
	color: #ffffff;
	font-size: 18px;
	font-weight: bold;
	text-align: center;
	position: absolute;
	top: 50%;
	transform: translateY(-50%);
	right: 10px;
}
