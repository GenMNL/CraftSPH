import torch


def _append_object(particle, target_key, num_new, values=None, copy_from_key=None):
    values = {} if values is None else values

    # append rows to each variable
    for path, obj in _iter_variables(particle):
        if not hasattr(obj, target_key):
            continue

        target = getattr(obj, target_key)

        # prefer exact path values
        if path in values:
            value = values[path]
        else:
            value_name = path.split(".")[-1]
            value = values.get(value_name, None)

        # copy source
        copy_from = None
        if copy_from_key is not None and hasattr(obj, copy_from_key):
            copy_from = getattr(obj, copy_from_key)

        # build appended rows
        if value is not None:
            if torch.is_tensor(value):
                rows = value.to(device=particle.device, dtype=target.dtype)
            else:
                rows = torch.tensor(value, dtype=target.dtype, device=particle.device)

            if rows.shape == target.shape[1:]:
                rows = rows.reshape(1, *target.shape[1:])
            rows = _repeat_single_row(rows, num_new)

            assert rows.shape == (num_new, *target.shape[1:])
        elif copy_from is not None and copy_from.shape[0] > 0:
            rows = _repeat_single_row(copy_from[:1], num_new)
        elif target.shape[0] > 0:
            rows = _repeat_single_row(target[:1], num_new)
        else:
            # empty object fallback
            rows = torch.zeros((num_new, *target.shape[1:]), dtype=target.dtype, device=target.device)

        setattr(obj, target_key, torch.cat([target, rows], dim=0))

    # sync particle count
    setattr(particle.num, target_key, getattr(particle.xyz, target_key).shape[0])


def _transfer_object(particle, source_key, target_key, mask):
    # select moved rows
    source_num = getattr(particle.xyz, source_key).shape[0]
    mask = mask.to(device=particle.device, dtype=torch.bool).reshape(-1)
    num_move = int(torch.sum(mask).item())
    if num_move == 0:
        return num_move

    # rows left in source
    keep = torch.logical_not(mask)

    # transfer matching variables
    for path, obj in _iter_variables(particle):
        # skip unrelated containers
        has_source = hasattr(obj, source_key)
        has_target = hasattr(obj, target_key)
        if not has_source or not has_target:
            continue

        source = getattr(obj, source_key)
        target = getattr(obj, target_key)
        has_matching_num = source.shape[0] == source_num
        has_matching_value_shape = source.shape[1:] == target.shape[1:]
        if not has_matching_num or not has_matching_value_shape:
            continue

        # moved rows
        rows = source[mask]
        # keep target object id
        if path == "object_id":
            obj_id = 0
            for item in getattr(particle, "objects", []):
                if item["key"] == target_key:
                    obj_id = item["id"]
                    break

            rows = torch.full((num_move, *target.shape[1:]), obj_id, dtype=target.dtype, device=target.device)

        setattr(obj, target_key, torch.cat([target, rows], dim=0))
        setattr(obj, source_key, source[keep])

    # sync particle counts
    setattr(particle.num, source_key, getattr(particle.xyz, source_key).shape[0])
    setattr(particle.num, target_key, getattr(particle.xyz, target_key).shape[0])
    return num_move


def _remove_object(particle, target_key, mask):
    # select removed rows
    num = getattr(particle.xyz, target_key).shape[0]
    mask = mask.to(device=particle.device, dtype=torch.bool).reshape(-1)
    num_remove = int(torch.sum(mask).item())
    if num_remove == 0:
        return num_remove

    # rows left in object
    keep = torch.logical_not(mask)

    # remove matching variables
    for _, obj in _iter_variables(particle):
        # skip unrelated containers
        if not hasattr(obj, target_key):
            continue

        value = getattr(obj, target_key)
        if value.shape[0] != num:
            continue

        setattr(obj, target_key, value[keep])

    # sync particle count
    setattr(particle.num, target_key, getattr(particle.xyz, target_key).shape[0])
    return num_remove


def _iter_variables(particle):
    skip = {"num", "neighbor", "bucket_indices"}

    # variable containers
    for name, obj in vars(particle).items():
        is_private = name.startswith("_")
        is_skipped = name in skip
        is_tensor = torch.is_tensor(obj)
        is_container = hasattr(obj, "__dict__")
        skip_parent = is_private or is_skipped or is_tensor or not is_container
        if skip_parent:
            continue

        # top-level variable
        if _has_object_tensor(obj, particle.object_keys):
            yield name, obj

        # nested variable containers
        for child_name, child in vars(obj).items():
            is_private = child_name.startswith("_")
            is_object_tensor = child_name in particle.object_keys
            is_tensor = torch.is_tensor(child)
            skip_child = is_private or is_object_tensor or is_tensor
            if skip_child:
                continue

            if not hasattr(child, "__dict__"):
                continue

            if not _has_object_tensor(child, particle.object_keys):
                continue

            # child variable
            yield f"{name}.{child_name}", child


def _repeat_single_row(rows, num_rows):
    if rows.shape[0] == 1 and num_rows > 1:
        rows = rows.repeat(num_rows, *([1]*(rows.dim() - 1)))
    return rows


def _has_object_tensor(obj, object_keys):
    for key in object_keys:
        if not hasattr(obj, key):
            continue

        value = getattr(obj, key)
        if torch.is_tensor(value):
            return True

    return False
