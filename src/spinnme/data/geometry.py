"""Observer geometry of solar images: pixel grids to Carrington surface coordinates."""
import numpy as np
from astropy import units as u
from astropy.coordinates import SkyCoord
from sunpy.coordinates import frames
from sunpy.map import all_coordinates_from_map

from spinnme.data.coordinates import (
    cartesian_to_spherical_matrix,
    image_p_angle,
    image_to_spherical_matrix,
    observer_ray_and_mu,
    spherical_to_cartesian,
)
from spinnme.data.fits import observer_velocity_from_header


def spherical_geometry_from_pixels(pixel_index, image_shape, wcs, obs_lon, obs_lat,
                                   p_angle, observer_distance, observer_velocity,
                                   Rs_per_ds, normalized_time, slit_pixel_world=None, slit_geometry=None,
                                   pixel_offset=None):
    """Reconstruct a batch's surface geometry from pixel IDs and frame metadata.

    WCS supplies helioprojective angles. Analytic ray/sphere intersection avoids
    constructing SunPy coordinate objects on every dataset read. ``pixel_offset``
    holds ``[dy, dx]`` per sample and displaces the sky position only (PSF
    sub-samples); the observer and detector coordinate stay those of the pixel.
    """
    row, column = np.divmod(pixel_index, image_shape[1])
    sky_row, sky_column = row, column
    if pixel_offset is not None:
        pixel_offset = np.asarray(pixel_offset, dtype=np.float64)
        sky_row, sky_column = row + pixel_offset[..., 0], column + pixel_offset[..., 1]
    if slit_geometry is not None:
        obs_lon, obs_lat, p_angle, observer_distance, observer_velocity = (
            np.asarray(slit_geometry[key])[column] for key in
            ('obs_lon', 'obs_lat', 'pAng', 'observer_distance', 'observer_velocity'))
    if slit_pixel_world is None and tuple(wcs.wcs.ctype) != ('HPLN-TAN', 'HPLT-TAN'):
        # Any valid solar WCS can use the SunPy coordinate path. TAN frames
        # retain the analytic ray/sphere fast path used by full-disk HMI.
        world = wcs.pixel_to_world(sky_column, sky_row)
        carrington = world.transform_to(frames.HeliographicCarrington)
        lon, lat = carrington.lon.to_value(u.rad), carrington.lat.to_value(u.rad)
        spherical = np.stack([np.ones_like(lon), np.pi/2-lat, lon], axis=-1)
        c2s = cartesian_to_spherical_matrix(spherical)
        rtp2img = np.swapaxes(image_to_spherical_matrix(lon, lat, obs_lon, obs_lat, p_angle,
                              observer_distance=observer_distance), -1, -2)
        ray, mu = observer_ray_and_mu(lon, lat, obs_lon, obs_lat, observer_distance)
        pixel_center = (np.asarray(image_shape)-1)/2
        pix = (np.stack([row,column],axis=-1)-pixel_center)/max(*pixel_center,1.)
        coords = np.concatenate([spherical_to_cartesian(spherical)/Rs_per_ds,
                                 np.full((*lon.shape,1),normalized_time)],axis=-1)
        return {'coords':coords, 'mu':mu[...,None],
                'image_p_angle': np.broadcast_to(p_angle, lon.shape)[..., None].copy(),
                'cartesian_to_spherical_transform':c2s, 'rtp_to_img_transform':rtp2img,
                'v_obs_los':(ray @ observer_velocity)[...,None], 'pix':pix}
    if slit_pixel_world is not None:
        slits = np.asarray(slit_pixel_world)
        if pixel_offset is None:
            x0, y0, dx, dy = slits[:, column]
        else:
            # Slit steps can be irregular: interpolate (or extrapolate) between neighbouring slits.
            if slits.shape[1] < 2:
                raise ValueError('A spatial PSF across the scan direction requires at least two slits.')
            lower = np.clip(np.floor(sky_column).astype(int), 0, slits.shape[1]-2)
            fraction = sky_column-lower
            x0, y0, dx, dy = slits[:, lower]*(1-fraction)+slits[:, lower+1]*fraction
        tx, ty = (x0+dx*sky_row)*u.arcsec.to(u.rad), (y0+dy*sky_row)*u.arcsec.to(u.rad)
    else:
        tx, ty = wcs.pixel_to_world_values(sky_column, sky_row)
        tx = np.asarray(tx) * u.Unit(wcs.wcs.cunit[0]).to(u.rad)
        ty = np.asarray(ty) * u.Unit(wcs.wcs.cunit[1]).to(u.rad)
    dx, dy, dz = np.cos(ty) * np.sin(tx), np.sin(ty), np.cos(ty) * np.cos(tx)
    discriminant = 1 - observer_distance ** 2 * (dx ** 2 + dy ** 2)
    with np.errstate(invalid='ignore'):
        travel = observer_distance * dz - np.sqrt(discriminant)
    surface = np.stack([travel * dx, travel * dy, observer_distance - travel * dz], axis=-1)
    # Observer-centered west/north/radial axes expressed in Carrington Cartesian.
    sl, cl, sb, cb = np.sin(obs_lon), np.cos(obs_lon), np.sin(obs_lat), np.cos(obs_lat)
    observer_basis = np.stack([np.stack([-sl, -sb*cl, cb*cl], axis=-1),
                               np.stack([cl, -sb*sl, cb*sl], axis=-1),
                               np.stack([np.zeros_like(sl), cb, sb], axis=-1)], axis=-2)
    xyz = np.einsum('...ij,...j->...i', observer_basis, surface)
    lon = np.arctan2(xyz[..., 1], xyz[..., 0])
    lat = np.arctan2(xyz[..., 2], np.hypot(xyz[..., 0], xyz[..., 1]))
    spherical = np.stack([np.ones_like(lon), np.pi / 2 - lat, lon], axis=-1)
    c2s = cartesian_to_spherical_matrix(spherical)
    rtp2img = np.swapaxes(image_to_spherical_matrix(
        lon, lat, obs_lon, obs_lat, p_angle, observer_distance=observer_distance,
    ), -1, -2)
    ray = np.stack([-dx, -dy, dz], axis=-1)
    v_obs_los = np.sum(ray*observer_velocity, axis=-1)
    pixel_center = (np.asarray(image_shape) - 1) / 2
    pix = (np.stack([row, column], axis=-1) - pixel_center) / max(*pixel_center, 1.)
    coords = np.concatenate([spherical_to_cartesian(spherical) / Rs_per_ds,
                             np.full((*lon.shape, 1), normalized_time)], axis=-1)
    return {'coords': coords, 'mu': rtp2img[..., 2, 0:1].copy(),
            'image_p_angle': np.broadcast_to(p_angle, lon.shape)[..., None].copy(),
            'cartesian_to_spherical_transform': c2s, 'rtp_to_img_transform': rtp2img,
            'v_obs_los': v_obs_los[..., None], 'pix': pix}


def load_v_observer_LOS(s_map, ray=None):
    if ray is None:
        carrington = all_coordinates_from_map(s_map).transform_to(frames.HeliographicCarrington)
        ray, _ = observer_ray_and_mu(
            carrington.lon.to_value(u.rad), carrington.lat.to_value(u.rad),
            s_map.carrington_longitude.to_value(u.rad), s_map.carrington_latitude.to_value(u.rad),
            (s_map.dsun / s_map.rsun_meters).to_value(u.dimensionless_unscaled),
        )
    # Preserve the FITS OBS_VW/OBS_VN/OBS_VR sign convention: a receding
    # observer contributes positive Doppler velocity at disk center.
    return ray @ observer_velocity_from_header(s_map.meta)


def require_observer_metadata(s_map):
    """Reject incomplete geometry instead of letting SunPy infer an observer."""
    required = ('DSUN_OBS',)
    missing = [key for key in required if key not in s_map.meta]
    if not any(key in s_map.meta for key in ('HGLN_OBS', 'CRLN_OBS', 'HAEX_OBS', 'HEEX_OBS')):
        missing.append('observer longitude (HGLN_OBS/CRLN_OBS or Cartesian observer)')
    if not any(key in s_map.meta for key in ('HGLT_OBS', 'CRLT_OBS', 'HAEZ_OBS', 'HEEZ_OBS')):
        missing.append('observer latitude (HGLT_OBS/CRLT_OBS or Cartesian observer)')
    if missing:
        raise ValueError(f'Explicit observer geometry metadata are required: {missing}')


def load_map_data(s_map, world_coordinates=None):
    require_observer_metadata(s_map)
    time = s_map.reference_date.to_datetime()
    # convert world coordinates to cartesian
    map_coords = (all_coordinates_from_map(s_map) if world_coordinates is None else
                  SkyCoord(world_coordinates[0]*u.arcsec, world_coordinates[1]*u.arcsec, frame=s_map.coordinate_frame))

    carrington_coords = map_coords.transform_to(frames.HeliographicCarrington)
    lat, lon = carrington_coords.lat.to_value(u.rad), carrington_coords.lon.to_value(u.rad)
    r = np.ones_like(lon)  # carrington_coords.radius
    # r = r * u.solRad if r.unit == u.dimensionless_unscaled else r
    # convert latitude to colatitude
    spherical_coords = np.stack([r, np.pi / 2 - lat, lon], -1)

    # create observer transform
    pAng = image_p_angle(s_map) * u.rad
    obs_lat = s_map.carrington_latitude.to(u.rad)
    obs_lon = s_map.carrington_longitude.to(u.rad)

    observer_distance = (s_map.dsun / s_map.rsun_meters).to_value(u.dimensionless_unscaled)
    ray, mu = observer_ray_and_mu(
        lon, lat, obs_lon.to_value(u.rad), obs_lat.to_value(u.rad), observer_distance,
    )
    mu = mu.astype(np.float32)

    # load observer velocity
    v_obs_los = load_v_observer_LOS(s_map, ray=ray).astype(np.float32)

    return {'mu': mu, 'v_obs_los': v_obs_los,
            'obs_lat': obs_lat, 'obs_lon': obs_lon, 'pAng': pAng,
            'observer_distance': observer_distance,
            'observer_velocity': observer_velocity_from_header(s_map.meta).tolist(),
            'time': time, 'geometry_time': s_map.reference_date.utc.isot,
            'spherical_coords': spherical_coords, 'wcs': s_map.wcs,
            'instrument': s_map.instrument, 'header': s_map.fits_header}

