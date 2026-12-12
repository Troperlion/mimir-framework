<?php
require dirname(__DIR__).'/config.php';
api(function($d) {
    if (isset($_SESSION['dataset_root']) && ($d['dataset_root'] ?? null) !== root())
        fail('Le dataset actif a changé dans un autre onglet. Rouvrez votre dossier.',409);
    $persisted = null;
    if (array_key_exists('settings',$d)) {
        if (!is_array($d['settings'])) fail('Configuration invalide.');
        $settings = validate_agent_settings(array_replace(agent_settings(),$d['settings']));
        $persisted = save_agent_settings($settings);
    }
    $settings = agent_settings();
    $result = ['settings'=>$settings, 'persisted'=>$persisted ?? isset($_SESSION['dataset_root'])];
    if ($d['list_models'] ?? false) {
        $url = $d['url'] ?? $settings['url'];
        if (!is_string($url)) fail('Adresse Ollama invalide.');
        $result = array_merge($result,ollama_available_models($url));
    }
    return $result;
});
