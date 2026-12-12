<?php
require dirname(__DIR__) . '/config.php';
api(function ($d) {
    $previousRoot = $_SESSION['dataset_root'] ?? null; $previousImages = $_SESSION['images'] ?? null; $previousMasks = $_SESSION['mask_links'] ?? null;
    try {
    $r = realpath($d['root'] ?? ''); if (!$r || !is_dir($r) || !is_readable($r) || $r === '/') fail('Choisissez un dossier lisible, autre que la racine système.');
    $_SESSION['dataset_root'] = $r; $images = []; $maskFiles = []; $annotated = []; $warnings = []; $identityIndex = []; $repairs = []; $media = [];
    with_lock(function () use (&$repairs, &$warnings) { repair_media_names($repairs, $warnings); normalize_dataset_images($repairs, $warnings); repair_dataset($repairs, $warnings); });
    $it = new RecursiveIteratorIterator(new RecursiveDirectoryIterator($r, FilesystemIterator::SKIP_DOTS), RecursiveIteratorIterator::LEAVES_ONLY, RecursiveIteratorIterator::CATCH_GET_CHILD);
    foreach ($it as $f) {
        if (!$f->isFile() || !in_array(strtolower($f->getExtension()), media_extensions(), true)) continue;
        $relative = substr($f->getPathname(), strlen($r) + 1);
        if (media_kind($relative) === 'image' && is_mask_path($relative)) { $maskFiles[] = $relative; continue; }
        try { $image = image_path($relative); } catch (Throwable $e) { $warnings[] = $relative . ' : ' . $e->getMessage(); http_response_code(200); continue; }
        try {
            $p = sidecar($image);
            if (is_file($p)) {
                $a = read_json($p);
                $imported = is_composer_annotation($a);
                if ($imported) import_composer_annotation($a, $image);
                else { validate_annotation($a, $image); $annotated[] = $relative; }
                foreach ($a['entities'] ?? [] as $entity) if (isset($entity['track'])) {
                    $track = $entity['track']; $id = $track['id'];
                    if (!isset($identityIndex[$id])) $identityIndex[$id] = ['id'=>$id,'name'=>$track['name'],'images'=>[],'conflicting_names'=>[]];
                    if ($identityIndex[$id]['name'] !== $track['name'] && !in_array($track['name'], $identityIndex[$id]['conflicting_names'], true)) {
                        $identityIndex[$id]['conflicting_names'][] = $track['name'];
                    }
                    if (!in_array($relative, $identityIndex[$id]['images'], true)) $identityIndex[$id]['images'][] = $relative;
                }
            }
        }
        catch (Throwable $e) { $warnings[] = $relative . ' : image ignorée — ' . $e->getMessage(); http_response_code(200); continue; }
        $images[] = $relative; $media[$relative] = media_info($image, false); $media[$relative]['bytes'] = $f->getSize();
    }
    sort($images, SORT_NATURAL); $_SESSION['images'] = $images;
    $imagesByKey = [];
    foreach ($images as $relative) if (media_kind($relative) === 'image') $imagesByKey[mask_key($relative)][] = $relative;
    $maskLinks = [];
    foreach ($maskFiles as $mask) {
        foreach ($imagesByKey[mask_key($mask)] ?? [] as $relative) $maskLinks[$relative][] = $mask;
    }
    $indexResult = with_lock(function () use ($d, $images, $maskLinks, $repairs) {
        $path = annotator_index_path();
        if (!$repairs && ($d['refresh_index'] ?? true) === false && is_file($path) && annotator_index_owned($path))
            return ['written'=>false,'path'=>'dataset.index.json','profile'=>'annotations'];
        return compose_annotator_index($images, $maskLinks);
    });
    if (isset($indexResult['warning'])) $warnings[] = $indexResult['warning'];
    $_SESSION['mask_links'] = $maskLinks;
    $s = with_lock(function () use ($annotated) { $s = state_read(); $s['annotated'] = $annotated; $s['dataset_root'] = root(); $s['updated_at'] = date(DATE_ATOM); atomic_write(state_path(), $s); return $s; });
    $last = array_search($s['last_image'] ?? '', $images, true); $resume = $last === false ? 0 : $last;
    if (isset($images[$resume]) && in_array($images[$resume], $annotated, true)) {
        for ($offset = 1; $offset <= count($images); $offset++) { $i = ($resume + $offset) % count($images); if (!in_array($images[$i], $annotated, true)) { $resume = $i; break; } }
    }
    $identities = array_values($identityIndex);
    usort($identities, static fn($a,$b) => strnatcasecmp($a['name'], $b['name']) ?: strcmp($a['id'], $b['id']));
    return ['vision_resize_height'=>agent_settings()['resize_height'],'root'=>$r,'images'=>$images,'mask_links'=>$maskLinks,'class_names'=>composer_class_names(),
        'media'=>$media,'repairs'=>$repairs,'index'=>$indexResult,'annotated'=>$annotated,'identities'=>$identities,'state'=>$s,'resume_index'=>$resume,'warnings'=>$warnings];
    } catch (Throwable $e) {
        if ($previousRoot === null) unset($_SESSION['dataset_root']); else $_SESSION['dataset_root'] = $previousRoot;
        if ($previousImages === null) unset($_SESSION['images']); else $_SESSION['images'] = $previousImages;
        if ($previousMasks === null) unset($_SESSION['mask_links']); else $_SESSION['mask_links'] = $previousMasks;
        throw $e;
    }
});
