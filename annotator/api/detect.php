<?php
require dirname(__DIR__) . '/config.php';
api(function ($d) {
    $image = image_path($d['image'] ?? ''); $info = media_info($image);
    $a = prefill_annotation(blank_annotation($image), $image, $info);
    $context = [];
    $path = sidecar($image);
    if (is_file($path)) {
        $source = read_json($path);
        if (is_composer_annotation($source)) $a = import_composer_annotation($source, $image);
        else $context = $source;
    }
    if (array_key_exists('context', $d)) {
        if (!is_array($d['context'])) fail('Contexte de préremplissage invalide.');
        $context = $d['context'];
    }
    if ($info['kind'] === 'image') {
        $a = detect_image_text($a, $image, $info);
        if (agent_settings()['vision_enabled']) {
            $a = detect_image_vision($a, $image, $info, decode_vision_preview($d), $context);
        } else {
            $a['detection_vision_skipped'] = true;
        }
    }
    return ['annotation'=>$a, 'media'=>$info];
});
