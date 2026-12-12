<?php
function default_prefill_system_prompt(): string
{
    return <<<'PROMPT'
Analyse attentivement l'image et retourne uniquement un objet JSON avec cette forme :
{"caption":"description précise et détaillée en français","identity":{"name":"","work":""},"character":{"species":"","locomotion_category":"","anatomy":""},"lighting":{"description":"","source":"","target":""},"composition":{"description":""},"entities":[{"id":"e1","label":"nom court","description":"détails visibles","role":"primary_subject|secondary_subject|object|background","bbox":[x1,y1,x2,y2]}],"attributes":[{"entity":"e1","property":"couleur","value":"rouge"}],"relations":[{"subject":"e1","predicate":"tient","object":"e2"}]}
Dans caption, écris un paragraphe de 6 à 8 phrases, environ 100 à 180 mots si l'image contient assez d'informations. Chaque phrase doit ajouter un fait visible distinct, sans répétition ni remplissage et de manière explicite et factuelle. Décris dans l'ordre : scène générale et nombre de sujets ; position, taille et orientation dans le cadre ; traits visibles du sujet ; caractéristiques physiques, anatomie visible et membres ; vêtements, couleurs et accessoires ; posture, direction du regard et gestes ; catégorie de locomotion ou appui ; objets et leurs positions relatives ; arrière-plan ; cadrage, lumière et ombres. Omet les catégories absentes ou impossibles à discerner.
Les sections identity et character sont obligatoires dans la réponse, avec tous leurs champs. Pour une image avec un personnage humain, animal ou fantastique visible, renseigne les caractéristiques observables de character même si tu ne reconnais ni son nom ni son œuvre : l’absence de nom reconnu ne justifie pas de laisser vides son espèce, sa locomotion visible ou son anatomie visible. Si aucun personnage n’est présent ou si une information est indiscernable, laisse uniquement les champs concernés vides.
Dans character.species, nomme une espèce humaine, animale réelle, mythologique ou fantastique seulement si elle est clairement reconnaissable ou explicitement identifiable, sinon laisse le champ vide. Dans character.locomotion_category, indique la catégorie anatomique pertinente : par exemple bipède, quadrupède, plantigrade, digitigrade, ongligrade, unguligrade, palmipède, nageoire, ailes, reptation, volant, anthropomorphique ou mixte. Décris seulement la locomotion clairement visible ; ne devine pas la fonction. Dans character.anatomy, fais une description anatomique claire, visuelle et explicite du personnage, sans filtre ni euphémisme sur les parties anatomiques visibles : silhouette générale, tête, visage, cheveux ou coiffure, oreilles, membres, mains ou pattes, pieds ou sabots, queue, ailes, cornes, organes génitaux visibles, poitrine, seins, mamelons, pilosité et autres caractéristiques corporelles. Utilise des termes anatomiques précis et ne mentionne que ce qui est réellement visible ; omets les parties cachées ou ambigus. Reste strictement fidèle à l'image et n'invente aucune information.
Si tu reconnais avec confiance un personnage de fiction (anime, manga, film ou autre œuvre), renseigne identity.name avec son nom et identity.work avec le titre de l'œuvre, puis cite aussi « nom de l'œuvre » dans la première phrase de caption. Pour une personnalité réelle que tu reconnais avec confiance, indique son nom et, si pertinent, son rôle public dans identity.name et identity.work. En cas de doute, laisse identity.name et identity.work vides et décris uniquement les traits visibles ; ne déduis pas une identité d'une simple ressemblance. Ne suppose pas l'âge, le genre, l'intention, le lieu, la fonction ou la matière. Pour un objet incertain, décris sa forme plutôt que sa fonction. Omet les détails cachés ou ambigus. Décris le style (photo, dessin, etc.) seulement s'il est évident. N'inclus pas le texte lisible, traité séparément par OCR.
Chaque entité possède un id unique et non vide (e1, e2, etc.). Ajoute les attributs visuels observables dans attributes (couleur, forme, tenue, posture, etc.), avec entity égal à l’id de l’entité concernée. Ajoute dans relations les interactions et positions relatives clairement visibles : subject et object sont les ids des entités et predicate décrit leur lien orienté (par exemple tient, regarde, à gauche de, devant). Référence uniquement des entités présentes dans entities ; ne déduis aucun attribut ou lien caché ou ambigu. Les listes attributes et relations peuvent être vides si rien n’est discernable.
Les coordonnées bbox sont normalisées entre 0 et 1000, origine en haut à gauche. Limite-toi à 30 entités, avec une description visuelle courte et un rôle parmi les valeurs indiquées. Les champs inconnus restent vides et la liste peut être vide.
PROMPT;
}

function default_agent_settings(): array
{
    $model = getenv('ANNOTATOR_VISION_MODEL');
    $context = getenv('ANNOTATOR_VISION_CONTEXT');
    $disabled = $model !== false && ($model === '' || strtolower($model) === 'off');
    return [
        'vision_enabled' => !$disabled,
        'ocr_enabled' => true, 'pose_enabled' => !$disabled,
        'model' => $model === false || $disabled ? 'qwen3-vl:2b' : $model,
        'url' => getenv('ANNOTATOR_OLLAMA_URL') ?: 'http://127.0.0.1:11434',
        'context' => $context === false || $context === '' ? 16384 : (int)$context,
        'resize_height' => 1024, 'timeout' => 240, 'temperature' => 0.1, 'system_prompt' => default_prefill_system_prompt(),
    ];
}
// The index is authoritative across sessions and dataset switches.
function agent_settings(): array
{
    if (isset($_SESSION['dataset_root'])) {
        $path = annotator_index_path();
        $document = is_file($path) ? read_json($path) : [];
        $saved = $document['annotator']['agent_settings'] ?? [];
        if (!is_array($saved)) fail('Configuration des agents invalide dans l’index.');
        return validate_agent_settings($saved);
    }
    return validate_agent_settings($_SESSION['agent_settings'] ?? []);
}

function save_agent_settings(array $settings): bool
{
    if (!isset($_SESSION['dataset_root'])) {
        $_SESSION['agent_settings'] = $settings;
        return false;
    }
    with_lock(function () use ($settings) {
        $path = annotator_index_path();
        if (!is_file($path)) compose_annotator_index($_SESSION['images'] ?? [], $_SESSION['mask_links'] ?? []);
        $document = read_json($path);
        // Add only our configuration namespace, preserving all profiles even
        // when the index was created by another tool.
        $document['annotator']['agent_settings'] = $settings;
        write_annotator_index($path, $document);
    });
    return true;
}

function ollama_available_models(string $url): array
{
    if (!valid_agent_url($url)) fail('Adresse Ollama locale invalide.');
    $context = stream_context_create(['http'=>['method'=>'GET', 'timeout'=>5,
        'follow_location'=>0, 'header'=>"Accept: application/json\r\n"]]);
    $stream = @fopen(rtrim($url,'/') . '/api/tags', 'rb', false, $context);
    if ($stream === false) return ['models'=>[], 'models_warning'=>'Ollama indisponible : impossible de charger les modèles.'];
    try { $raw = stream_get_contents($stream, 1024 * 1024 + 1); }
    finally { fclose($stream); }
    $document = is_string($raw) && strlen($raw)<=1024*1024 ? json_decode($raw,true) : null;
    if (!is_array($document) || !is_array($document['models'] ?? null))
        return ['models'=>[], 'models_warning'=>'La liste des modèles renvoyée par Ollama est invalide.'];
    $names = [];
    foreach ($document['models'] as $model) {
        $name = is_array($model) ? ($model['name'] ?? $model['model'] ?? null) : null;
        if (is_string($name) && trim($name)!=='' && strlen($name)<=200) $names[] = $name;
    }
    $names = array_values(array_unique($names)); natcasesort($names);
    return ['models'=>array_values($names)];
}

function valid_agent_url(string $url): bool
{
    $p = parse_url($url);
    return is_array($p) && ($p['scheme'] ?? '') === 'http' &&
        in_array(strtolower($p['host'] ?? ''), ['localhost','127.0.0.1','::1','[::1]'], true) &&
        !isset($p['user']) && !isset($p['pass']) &&
        !isset($p['query']) && !isset($p['fragment']) && in_array($p['path'] ?? '', ['', '/'], true);
}
function validate_agent_settings(array $s): array
{
    $defaults = default_agent_settings();
    if (array_diff(array_keys($s), array_keys($defaults))) fail('Réglage d’agent inconnu.');
    $s = array_replace($defaults, $s);
    foreach (['vision_enabled','ocr_enabled','pose_enabled'] as $key)
        if (!is_bool($s[$key])) fail('Activation d’agent invalide.');
    if (!is_string($s['model']) || trim($s['model']) === '' || strlen($s['model']) > 200) fail('Nom de modèle invalide.');
    if (!is_string($s['url']) || !valid_agent_url($s['url'])) fail('Ollama doit utiliser une adresse HTTP locale sans identifiants.');
    foreach (['context'=>[1024,65536], 'timeout'=>[10,600], 'resize_height'=>[1,1024]] as $key=>$bounds)
        if (!is_int($s[$key]) || $s[$key]<$bounds[0] || $s[$key]>$bounds[1]) fail('Valeur invalide : '.$key);
    if (!is_numeric($s['temperature']) || !is_finite((float)$s['temperature']) || $s['temperature']<0 || $s['temperature']>2) fail('Température invalide.');
    if (!is_string($s['system_prompt']) || strlen($s['system_prompt'])>65536) fail('Le prompt système doit être un texte de 65536 octets maximum.');
    $s['model']=trim($s['model']); $s['url']=rtrim($s['url'],'/');
    return $s;
}
