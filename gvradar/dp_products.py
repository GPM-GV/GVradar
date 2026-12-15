# ***************************************************************************************
'''
Rainfall product generation from Dual Pol data, utilizing PyArt.

Developed by the NASA GPM-GV group
V0.5 - 12/06/2021 - update by Jason Pippitt NASA/GSFC/SSAI
V1.0 - 11/01/2022 - update by Jason Pippitt NASA/GSFC/SSAI
V1.5 - 02/02/2024 - update by Jason Pippitt NASA/GSFC/SSAI
'''
# ***************************************************************************************

from __future__ import print_function
import numpy as np
import os
os.environ['PYART_QUIET'] = '1'  # Suppress PyART citation
import pyart
import datetime
from scipy.special import gamma
from gvradar import (common as cm, plot_images as pi)
from csu_radartools import (csu_fhc, csu_liquid_ice_mass, csu_blended_rain, 
                            csu_dsd, csu_kdp, csu_misc, fundamentals)

# ***************************************************************************************

def dbz_to_zlin(dz):
    """dz = Reflectivity (dBZ), returns Z (mm^6 m^-3)"""
    return 10.**(np.asarray(dz)/10.)

# ***************************************************************************************

def zlin_to_dbz(Z):
    """Z (mm^6 m^-3), returns dbz = Reflectivity (dBZ) """
    return 10. * np.log10(np.asarray(Z))

# ***************************************************************************************

def add_csu_fhc(self):
    
    # Run Summer HID

    if self.do_HID_summer:
        print('    Add Summer HID field to radar...')
        try:
            fh = csu_fhc.csu_fhc_summer(dz=self.dz, zdr=self.dr, rho=self.rh, kdp=self.kd, use_temp=True,
                                        T=self.radar_T, band=self.radar_band, verbose=False,
                                        use_trap=False, method='hybrid')
        except Exception as e:
            print(f"An error occurred: {e}")
            print(' ',"No precip FH will be -32767.0", '', sep='\n')
            fh = self.radar.fields['CZ']['data'].copy()      
            fh = (fh * 0) - 32767.0                                
        
        self.radar = cm.add_field_to_radar_object(fh, self.radar, field_name = 'FH',
                                                  units='Unitless', long_name='Summer Hydrometeor ID', 
                                                  standard_name='Summer Hydrometeor ID', dz_field='CZ') 

    # Run Winter HID
    if self.do_HID_winter:
        print('    Add Winter HID field to radar...')

        if self.scan_type == 'PPI':
            print('    DEBUG: Calculating azimuths and SNR...')
            azimuths = self.radar.azimuth['data']
            sn = pyart.retrieve.simple_moment_calculations.calculate_snr_from_reflectivity(self.radar,refl_field='CZ',toa=15000.0)
            sndat = sn['data'][:]
            self.radar = cm.add_field_to_radar_object(sndat,self.radar,field_name='SN',dz_field='CZ')
            sndat = np.ma.masked_array(sndat)
            nsect = 36
            print('    DEBUG: SNR calculation complete')
        
        rheights = self.radar_z/1000.
        minRH = 0.5
        
        print(f'    DEBUG: rheights shape = {rheights.shape}')
        print(f'    DEBUG: dz shape = {self.dz.shape}')

        if self.scan_type == 'RHI':
           fw = csu_fhc.run_winter(dz=self.dz, zdr=self.dr, kdp=self.kd, rho=self.rh, 
                                   expected_ML=self.expected_ML, sn = None, T = self.radar_T, 
                                   heights = rheights, scan_type = self.scan_type, verbose = False,
                                   use_temp = True, band = self.radar_band, minRH=minRH,
                                   return_scores = False)
        else:
            fw = csu_fhc.run_winter(dz=self.dz, zdr=self.dr, kdp=self.kd, rho=self.rh, azimuths=azimuths,
                                    expected_ML=self.expected_ML, T = self.radar_T, heights = rheights, 
                                    nsect=nsect, scan_type = self.scan_type, verbose = False, 
                                    use_temp = True, band=self.radar_band, minRH=minRH,
                                    return_scores=False ,sn_thresh=self.snthresh, sn=sndat)
            if self.no_temp:
                fnt = csu_fhc.run_winter(dz=self.dz, zdr=self.dr, kdp=self.kd, rho=self.rh, azimuths=azimuths,
                                    T = None, heights = rheights, 
                                    nsect=nsect, scan_type = self.scan_type, verbose = False, 
                                    use_temp = False, band=self.radar_band, minRH=minRH,
                                    return_scores=False ,sn_thresh=self.snthresh, sn=sndat)

                self.radar = cm.add_field_to_radar_object(fnt, self.radar, field_name = 'NT',
                                                  units='Unitless', long_name='No TEMP Winter Hydrometeor ID',
                                                  standard_name='no TEMP Winter Hydrometeor ID',
                                                  dz_field='CZ')
        print('    DEBUG: Adding FW field to radar...')
        self.radar = cm.add_field_to_radar_object(fw, self.radar, field_name = 'FW',
                                                  units='Unitless', long_name='Winter Hydrometeor ID',
                                                  standard_name='Winter Hydrometeor ID',
                                                  dz_field='CZ')                            

        print('    DEBUG: Winter HID complete!')
    return self.radar
# ***************************************************************************************

def add_hydroclass(self):

    ec = pyart.retrieve.hydroclass_semisupervised(self.radar, 
                        refl_field="CZ",
                        zdr_field="DR", 
                        rhv_field="RH", 
                        kdp_field="KD", 
                        temp_field="TEMP")["hydro"]

    ec_dict = {"data": ec, "units": "Unitless",
                "long_name": "Radar Echo Classification", "_FillValue": -32767.0,
                "standard_name": "Radar Echo Classification",}

    self.radar.add_field("EC", ec)
    
    return self.radar

# ***************************************************************************************

def add_csu_liquid_ice_mass(self):

    print('    Calculating water and ice mass...')

    try:
        mw, mi = csu_liquid_ice_mass.calc_liquid_ice_mass(self.dz, self.dr, self.radar_z/1000.0, T=self.radar_T)
    except:
        print(' ',"No precip MW and MI will be -32767.0", '', sep='\n')
        mw = self.radar.fields['CZ']['data'].copy()
        mi = self.radar.fields['CZ']['data'].copy()

    self.radar = cm.add_field_to_radar_object(mw, self.radar, field_name='MW', units='g m-3',
                                 long_name='Liquid Water Mass',
                                 standard_name='Liquid Water Mass',
                                 dz_field='CZ')

    self.radar = cm.add_field_to_radar_object(mi, self.radar, field_name='MI', units='g m-3',
                                 long_name='Ice Water Mass',
                                 standard_name='Ice Water Mass',
                                 dz_field='CZ')
    return self.radar

# ***************************************************************************************

def add_csu_blended_rain(self):

    print('    Calculating blended rainfall field...')

    try:
        rain, method = csu_blended_rain.csu_hidro_rain(dz=self.dz, zdr=self.dr, 
                                                       kdp=self.kd, fhc=self.fh,
                                                       band=self.radar_band)
    except Exception as e:
        print(f"An error occurred: {e}")
        print(' ',"No precip RC will be -32767.0", '', sep='\n')
        rain = self.radar.fields['CZ']['data'].copy()      
        rain = (rain * 0) - 32767.0                                         
    
    # Set fill to zero
    rain = np.ma.filled(rain, fill_value=0.0)

    # Max rain rate test
    rc_max = np.greater(rain,300)
    rain[rc_max] = rain[rc_max] * -1.0

    # HID ice threshold
    if self.de_ice:
        print('    Removing HID ice from rainrate...')
        rain = remove_ice(rain, self.fh)

    rc_dict = {"data": rain, "units": "mm/h",
                "long_name": "HIDRO Rainfall Rate", "_FillValue": -32767.0,
                "standard_name": "HIDRO Rainfall Rate",}
    
    self.radar.add_field("RC", rc_dict, replace_existing=True)
    
    return self.radar

# ***************************************************************************************

def add_csu_blended_rain_tropical(self):

    print('    Calculating blended rainfall TROPICAL field...')

    try:
        raint, method = csu_blended_rain.calc_blended_rain_tropical(dz=self.dz, zdr=self.dr, 
                                                   kdp=self.kd, fhc=self.fh,
                                                   band=self.radar_band)
    except Exception as e:
        print(f"An error occurred: {e}")
        print(' ',"No precip RT will be -32767.0", '', sep='\n')
        raint = self.radar.fields['CZ']['data'].copy()      
        raint = (raint * 0) - 32767.0                                         
    
    # Set fill to zero
    raint = np.ma.filled(raint, fill_value=0.0)

    # Max rain rate test
    rt_max = np.greater(raint,300)
    raint[rt_max] = raint[rt_max] * -1.0

    # HID ice threshold
    if self.de_ice:
        print('    Removing HID ice from rainrate...')
        raint = remove_ice(raint, self.fh)

    rt_dict = {"data": raint, "units": "mm/h",
                "long_name": "Tropical Rainfall Rate", "_FillValue": -32767.0,
                "standard_name": "Tropical Rainfall Rate",}
    self.radar.add_field("RT", rt_dict, replace_existing=True)
    
    return self.radar

# ***************************************************************************************

def add_polZR_rr(self):

    rp = np.zeros((self.radar.nrays, self.radar.ngates), dtype=float)
    #rp = 0.0 * self.dz

    use_nw = False
    if use_nw:
        # If NW exsits use to compute RP
        print('    Calculating PolZR rain rate with Ali NW')
        nw = self.radar.fields['NW']['data']
        rp = get_bringi_rainrate_nw(rp,self.dz,self.dr,self.kd,self.rh,nw,self.fh)
    else:
        # IF no NW compute with equations
        print('    Calculating PolZR rain rate with computed NW')
        rp, nw, method = get_bringi_rainrate(self,rp,self.dz,self.dr,self.kd,self.rh,self.fh)

    # Set fill to zero
    rp = np.ma.filled(rp, fill_value=0.0)

    # Max rain rate test
    rp_max = np.greater(rp,300)
    rp[rp_max] = rp[rp_max] * -1.0

    # HID ice threshold
    if self.de_ice:
        print('    Removing HID ice from rainrate...')
        rp = remove_ice(rp, self.fh)

    rp_dict = {"data": rp, "units": "mm/h",
               "long_name": "Polzr_Rain_Rate", "_FillValue": -32767.0,
               "standard_name": "Polzr_Rain_Rate",}
    self.radar.add_field("RP", rp_dict, replace_existing=True)

    return self.radar         

# ***************************************************************************************

def add_ra_pyART(self):

    print('    Calculating RA...')

    ''''
    spec_at, cor_z = pyart.correct.calculate_attenuation(
                 self.radar, 0, refl_field= 'CZ', 
                 ncp_field= None, rhv_field='RH', 
                 phidp_field= 'PH')
    '''
    out = pyart.correct.calculate_attenuation_zphi(
                self.radar,
                refl_field= 'CZ', 
                phidp_field="PH",
                temp_field="TEMP",
                temp_ref="TEMP")

    spec_at, pia, cor_z, spec_diff_at, pida, cor_zdr = out
    self.radar.add_field('specific_attenuation', spec_at)

    # Filter where specific_attenuation <= 0
    spec_at['data'][np.where(spec_at['data'] <= 0.0)] = np.nan

    # Plug our number in for Alpha and Beta
    ra_field = pyart.retrieve.est_rain_rate_a(self.radar, a_field='specific_attenuation',
                                           alpha = 3100.0, beta= 1.03,
                                           rr_field='RC')
    self.radar.add_field('RA',ra_field)

    return self.radar

# ***************************************************************************************
    
def add_ra(self):
    """
    Calculate attenuation-based rain rate (RA) following Ryzhkov et al. 2014.
    Uses PhiDP thresholding to identify reliable rain estimates.
    
    Reference: Ryzhkov et al. 2014, J. Appl. Meteor. Climatol.
    """
    
    print('    Calculating RA rain rate...')
    
    try:
        # Parameters from IDL
        B_COEFF = 0.65
        ALPHA = 0.025
        max_range = 200.0  # km
        delta_phi_thresh = 3.0  # degrees
        lambda_wavelength = 10.2  # GHz (S-band)
        
        # Check for required fields
        if 'HEIGHT' not in self.radar.fields.keys():
            print('    Error: HEIGHT field not found')
            return self.radar
        if 'TEMP' not in self.radar.fields.keys():
            print('    Error: TEMP field not found')
            return self.radar
        if 'PH' not in self.radar.fields.keys():
            print('    Error: PH field not found')
            return self.radar
        if 'CZ' not in self.radar.fields.keys():
            print('    Error: CZ field not found')
            return self.radar
        if 'RC' not in self.radar.fields.keys():
            print('    Error: RC field required as fallback')
            return self.radar
        
        print('    All required fields found')
        
        # Find a ray with valid temperature and height data
        # Try first 10 rays to find valid data
        temp_data = None
        height_data_raw = None
        
        for ray_idx in range(min(10, self.radar.nrays)):
            temp_candidate = self.radar.fields['TEMP']['data'][ray_idx, :]
            height_candidate = self.radar.fields['HEIGHT']['data'][ray_idx, :]
            
            temp_valid = ~np.ma.getmaskarray(temp_candidate)
            height_valid = ~np.ma.getmaskarray(height_candidate)
            
            if np.any(temp_valid) and np.any(height_valid):
                temp_data = temp_candidate
                height_data_raw = height_candidate
                print(f'    Using ray {ray_idx} for temperature/height profile')
                break
        
        if temp_data is None or height_data_raw is None:
            print('    Error: No rays with valid temperature/height data found')
            # Add RA as copy of RC and continue
            ra_data = self.radar.fields['RC']['data'].copy()
            ra_dict = {
                "data": ra_data,
                "units": "mm/h",
                "long_name": "Attenuation-based Rainfall Rate (Ryzhkov)",
                "_FillValue": -32767.0,
                "standard_name": "Attenuation-based Rainfall Rate",
            }
            self.radar.add_field("RA", ra_dict, replace_existing=True)
            return self.radar
        
        print('    Extracted temp and height data')
        
        # Determine if height is in meters or km based on magnitude
        # If max height > 100, assume it's in meters already
        valid_height_mask = ~np.ma.getmaskarray(height_data_raw)
        if np.any(valid_height_mask):
            max_height = np.max(height_data_raw[valid_height_mask])
            if max_height > 100:
                # Already in meters
                height_data = height_data_raw.copy()
            else:
                # In km, convert to meters
                height_data = height_data_raw * 1000.0
        else:
            print('    Error: No valid height data found')
            return self.radar
        
        print(f'    Height data processed (max: {max_height:.1f})')
        
        # Find valid (non-masked) temperature and height values
        temp_valid_mask = ~np.ma.getmaskarray(temp_data)
        combined_valid_mask = temp_valid_mask & valid_height_mask
        
        if not np.any(combined_valid_mask):
            print('    Error: No valid temperature/height data found')
            return self.radar
        
        print(f'    Found {np.sum(combined_valid_mask)} valid temp/height points')
        
        # Get valid temperature and height arrays
        valid_temps = temp_data[combined_valid_mask]
        valid_heights = height_data[combined_valid_mask]
        
        # Sort by height (ascending order)
        sort_indices = np.argsort(valid_heights)
        valid_temps_sorted = valid_temps[sort_indices]
        valid_heights_sorted = valid_heights[sort_indices]
        
        # Get first valid temperature as surface temperature
        T_surface = float(valid_temps_sorted[0])
        
        print('    Searching for freezing level...')
        
        # Find melting level (height where temp first goes below 0°C)
        freezing_mask = valid_temps_sorted <= 0.0
        if np.any(freezing_mask):
            freeze_idx = np.where(freezing_mask)[0][0]
            
            if freeze_idx > 0:
                # Check if there's a reasonable temperature gradient
                # (gap in height < 1000m means continuous data)
                height_gap = valid_heights_sorted[freeze_idx] - valid_heights_sorted[freeze_idx - 1]
                temp_gap = valid_temps_sorted[freeze_idx - 1] - valid_temps_sorted[freeze_idx]
                
                if height_gap < 1000:
                    # Continuous data, use height below freezing
                    H_ml = float(valid_heights_sorted[freeze_idx - 1])
                    T_ml = float(valid_temps_sorted[freeze_idx - 1])
                    print(f'    Continuous data: using height below freezing')
                else:
                    # Large gap in data, use the actual freezing level height
                    # This is more conservative and prevents including ice regions
                    H_ml = float(valid_heights_sorted[freeze_idx])
                    T_ml = float(valid_temps_sorted[freeze_idx])
                    print(f'    Large height gap ({height_gap:.0f}m) detected: using actual freezing level')
            else:
                # Freezing at surface
                H_ml = float(valid_heights_sorted[0])
                T_ml = 0.0
        else:
            # No freezing level found - assume 4 km
            H_ml = 4000.0
            T_ml = float(valid_temps_sorted[-1])
            print(f'    Warning: No freezing level found (min temp: {np.min(valid_temps_sorted):.1f}C), using default 4000 m')
        
        print(f'    Surface temperature: {T_surface:.1f} C')
        print(f'    Melting level height/temp: {H_ml:.1f} m / {T_ml:.1f} C')
        
        # Initialize RA as copy of RC (fallback values)
        ra_data = self.radar.fields['RC']['data'].copy()
        
        # Get range array in km
        ranges = self.radar.range['data'] / 1000.0
        
        print(f'    Processing {self.radar.nsweeps} sweeps...')
        
        # Process each sweep
        total_valid_rays = 0
        total_rays_checked = 0
        dphi_values = []
        
        for sweep_idx in range(self.radar.nsweeps):
            sweep_slice = self.radar.get_slice(sweep_idx)
            
            # Get sweep data
            cz_sweep = self.radar.fields['CZ']['data'][sweep_slice, :]
            ph_sweep = self.radar.fields['PH']['data'][sweep_slice, :]
            rc_sweep = self.radar.fields['RC']['data'][sweep_slice, :]
            
            # Get height data for sweep - use same logic as above
            height_sweep_raw = self.radar.fields['HEIGHT']['data'][sweep_slice, :]
            if max_height > 100:
                height_sweep = height_sweep_raw.copy()
            else:
                height_sweep = height_sweep_raw * 1000.0
            
            # Determine range limits (0-125 km for PhiDP check)
            r_mask = (ranges >= 0) & (ranges <= 125)
            if not np.any(r_mask):
                print(f'    Sweep #{sweep_idx}: No valid range gates')
                continue
            r1 = np.where(r_mask)[0][0]
            r2 = np.where(r_mask)[0][-1]
            
            valid_ray_count = 0
            rays_with_valid_phidp = 0
            
            # Loop through rays
            nrays = sweep_slice.stop - sweep_slice.start
            for ray_idx in range(nrays):
                global_ray_idx = sweep_slice.start + ray_idx
                total_rays_checked += 1
                
                # Get PhiDP data for this ray (within 125 km)
                ph_ray = ph_sweep[ray_idx, r1:r2+1]
                
                # Find valid PhiDP values
                valid_mask = ~np.ma.getmaskarray(ph_ray) & (ph_ray > -999)
                
                if np.sum(valid_mask) > 0:
                    rays_with_valid_phidp += 1
                    valid_indices = np.where(valid_mask)[0]
                    ibeg = valid_indices[0]
                    iend = valid_indices[-1]
                    
                    ph1 = float(ph_ray[ibeg])
                    ph2 = float(ph_ray[iend])
                    dph = ph2 - ph1
                    
                    # Store dphi for statistics
                    if sweep_idx == 0 and len(dphi_values) < 100:  # Store first 100 from first sweep
                        dphi_values.append(dph)
                    
                    # Check if delta PhiDP exceeds threshold
                    if dph > delta_phi_thresh:
                        # Calculate RA for this ray
                        ra_ray = calculate_ra_ryzhkov(self,
                            cz_sweep[ray_idx, :],
                            rc_sweep[ray_idx, :],
                            height_sweep[ray_idx, :],
                            ranges,
                            T_surface,
                            H_ml,
                            dph,
                            B_COEFF,
                            ALPHA,
                            lambda_wavelength,
                            max_range
                        )
                        
                        # Update RA data
                        ra_data[global_ray_idx, :] = ra_ray
                        valid_ray_count += 1
            
            if rays_with_valid_phidp > 0:
                print(f'    Sweep #{sweep_idx}: {rays_with_valid_phidp}/{nrays} rays with valid PhiDP, {valid_ray_count} passed threshold')
            total_valid_rays += valid_ray_count
        
        # Show PhiDP statistics
        if len(dphi_values) > 0:
            print(f'    Delta PhiDP statistics (first sweep): min={np.min(dphi_values):.1f}, max={np.max(dphi_values):.1f}, mean={np.mean(dphi_values):.1f} deg')
            print(f'    Threshold = {delta_phi_thresh:.1f} deg')
        
        if total_valid_rays > 0:
            print(f'    Total: {total_valid_rays}/{total_rays_checked} rays passed PhiDP threshold test')
        else:
            print(f'    Warning: No rays passed PhiDP threshold test (checked {total_rays_checked} rays)')
        
        # Add RA field to radar
        ra_dict = {
            "data": ra_data,
            "units": "mm/h",
            "long_name": "Attenuation-based Rainfall Rate (Ryzhkov)",
            "_FillValue": -32767.0,
            "standard_name": "Attenuation-based Rainfall Rate",
        }
        self.radar.add_field("RA", ra_dict, replace_existing=True)
        
        # Apply de-icing if requested
        if self.de_ice and 'FH' in self.radar.fields.keys():
            print('    Removing HID ice from RA rainrate...')
            ra_cleaned = self.radar.fields['RA']['data'].copy()
            ra_cleaned = remove_ice(ra_cleaned, self.radar.fields['FH']['data'])
            ra_dict['data'] = ra_cleaned
            self.radar.add_field("RA", ra_dict, replace_existing=True)
        
        print('    RA Rain Estimates finished')
        
    except Exception as e:
        print(f'    ERROR in add_ra: {str(e)}')
        import traceback
        traceback.print_exc()
        # Add RA field as copy of RC so processing can continue
        ra_data = self.radar.fields['RC']['data'].copy()
        ra_dict = {
            "data": ra_data,
            "units": "mm/h",
            "long_name": "Attenuation-based Rainfall Rate (Ryzhkov)",
            "_FillValue": -32767.0,
            "standard_name": "Attenuation-based Rainfall Rate",
        }
        self.radar.add_field("RA", ra_dict, replace_existing=True)
    
    return self.radar

# ***************************************************************************************

def calculate_ra_ryzhkov(self, cz_ray, rc_ray, height_ray, ranges, 
                              T_surface, H_ml, dphi, B_COEFF, ALPHA, 
                              lambda_wavelength, max_range):
    """
    Faster vectorized version of RA calculation.
    """
    
    missing = -32767.0
    b = B_COEFF
    
    # Start with RC as default
    ra_ray = rc_ray.copy()
    
    # Calculate temperature-dependent coefficient c1
    c1 = (2.23 + 0.078 * T_surface + 0.00085 * T_surface**2) * 1000.0
    c2 = 1.0 - 0.26 * (11.0 - lambda_wavelength)
    
    # Calculate PIA and C
    PIA = ALPHA * dphi
    C = np.exp(0.23 * b * PIA) - 1.0
    
    # Find valid gates
    valid_range_mask = (ranges <= max_range) & (height_ray <= H_ml)
    good_dbz_mask = ~np.ma.getmaskarray(cz_ray) & (cz_ray > missing) & valid_range_mask
    
    if not np.any(good_dbz_mask):
        return ra_ray
    
    # Get all valid dBZ and convert to linear Z
    dbz_all = cz_ray.copy()
    dbz_all[~good_dbz_mask] = 0  # Set invalid to 0 (will become 1 in linear space)
    zlin_all = np.where(good_dbz_mask, 10.0 ** (0.1 * dbz_all), 0)
    
    # Calculate integral over entire ray (Eq. 13)
    i_r1_r2 = 0.46 * b * np.sum(zlin_all[good_dbz_mask]) ** b
    
    if i_r1_r2 == 0:
        return ra_ray
    
    # Vectorized calculation of cumulative integrals from each gate to end
    # Use cumsum in reverse to get "sum from i to end"
    zlin_reversed = zlin_all[::-1]
    good_reversed = good_dbz_mask[::-1]
    
    # Compute cumulative sum from end to start, then reverse back
    cumsum_reversed = np.nancumsum(np.where(good_reversed, zlin_reversed, 0))
    cumsum_forward = cumsum_reversed[::-1]
    
    # Calculate i_r_r2 for all gates at once
    i_r_r2_all = 0.46 * b * cumsum_forward ** b
    
    # Calculate attenuation factor for all gates
    numerator = C * (zlin_all ** b)
    denominator = i_r1_r2 + C * i_r_r2_all
    
    # Avoid division by zero
    valid_calc = good_dbz_mask & (denominator > 0)
    
    if not np.any(valid_calc):
        return ra_ray
    
    # Calculate rain rate
    atten = np.zeros_like(numerator)
    atten[valid_calc] = numerator[valid_calc] / denominator[valid_calc]
    rain_rate = c1 * c2 * (atten ** 1.03)
    
    # Apply limits and update only valid gates
    valid_rain = valid_calc & (rain_rate >= 0) & (rain_rate <= 300)
    ra_ray[valid_rain] = rain_rate[valid_rain]
    
    return ra_ray

def calculate_ra_ryzhkov_old(self, cz_ray, rc_ray, height_ray, ranges, 
                          T_surface, H_ml, dphi, B_COEFF, ALPHA, 
                          lambda_wavelength, max_range):
    """
    Calculate attenuation-based rain rate for a single ray using 
    Ryzhkov et al. 2014 methodology.
    
    Parameters:
    -----------
    cz_ray: reflectivity for ray (dBZ)
    rc_ray: Cifelli rain rate for ray (fallback, mm/h)
    height_ray: heights for ray (m)
    ranges: range array (km)
    T_surface: surface temperature (C)
    H_ml: melting level height (m)
    dphi: total PhiDP change (degrees)
    B_COEFF: B coefficient (typically 0.6-0.9, default 0.65)
    ALPHA: Alpha coefficient (default 0.025)
    lambda_wavelength: radar wavelength (GHz, 10.2 for S-band)
    max_range: maximum range for calculation (km)
    
    Returns:
    --------
    ra_ray: attenuation-corrected rain rate array (mm/h)
    """
    
    missing = -32767.0
    b = B_COEFF
    
    # Start with RC as default
    ra_ray = rc_ray.copy()
    
    # Calculate temperature-dependent coefficient c1 (Ryzhkov et al. 2014)
    c1 = (2.23 + 0.078 * T_surface + 0.00085 * T_surface**2) * 1000.0
    
    # Calculate wavelength-dependent coefficient c2
    c2 = 1.0 - 0.26 * (11.0 - lambda_wavelength)
    
    # Calculate PIA (Path Integrated Attenuation) from Eq. 15
    PIA = ALPHA * dphi
    
    # Calculate C from Eq. 8
    C = np.exp(0.23 * b * PIA) - 1.0
    
    # Find all valid reflectivity gates (for full integration)
    good_mask = ~np.ma.getmaskarray(cz_ray) & (cz_ray > missing)
    
    if not np.any(good_mask):
        return ra_ray
    
    # Get valid dBZ and convert to linear Z
    dbz_valid = cz_ray[good_mask]
    zlin_all = 10.0 ** (0.1 * dbz_valid.astype(float))
    
    # Calculate integral over entire ray (Eq. 13)
    i_r1_r2 = 0.46 * b * np.sum(zlin_all) ** b
    
    # Find valid range gates (within max_range and below melting level)
    valid_range_mask = (ranges <= max_range) & (height_ray <= H_ml)
    valid_indices = np.where(valid_range_mask)[0]
    
    if len(valid_indices) == 0:
        return ra_ray
    
    # Process each valid gate
    for i, irng in enumerate(valid_indices):
        # Get dBZ at this gate
        dbz_gate = cz_ray[irng]
        
        # Skip if missing
        if np.ma.is_masked(dbz_gate) or dbz_gate <= missing:
            continue
        
        # Convert to linear Z
        zlin1 = 10.0 ** (0.1 * float(dbz_gate))
        
        # Get reflectivity from this gate to end of valid range (Eq. 14)
        # This is the remaining gates from current position to end
        remaining_indices = valid_indices[i:]
        z_remaining = cz_ray[remaining_indices]
        
        # Find good values in remaining gates
        good_remaining = ~np.ma.getmaskarray(z_remaining) & (z_remaining > missing)
        
        if not np.any(good_remaining):
            continue
        
        # Convert remaining valid reflectivities to linear
        zlin_remaining = 10.0 ** (0.1 * z_remaining[good_remaining].astype(float))
        
        # Calculate integral from r to r2 (Eq. 14)
        i_r_r2 = 0.46 * b * np.sum(zlin_remaining) ** b
        
        # Calculate attenuation factor
        numerator = C * (zlin1 ** b)
        denominator = i_r1_r2 + C * i_r_r2
        
        if denominator > 0:
            atten = numerator / denominator
            
            # Calculate rain rate (main equation from Ryzhkov et al.)
            rain_rate = c1 * c2 * (atten ** 1.03)
            
            # Apply reasonable limits
            if 0 <= rain_rate <= 300:
                ra_ray[irng] = rain_rate
        
    return ra_ray

# ***************************************************************************************

def get_gatlin_DM(self):

    print('    Calculating Gatlin C Band DM...')

    dm = np.zeros((self.radar.nrays, self.radar.ngates), dtype=float)
    
    # Compute dm for valid ZDR
    bad_zdr = np.logical_or(self.dr < -0.2, self.dr > 4.7)
    dm = 0.5969 +  1.7953 * self.dr - 1.1111 * self.dr**2 + 0.5171 * self.dr**3 - 0.1360 * self.dr**4 + 0.0142 * self.dr**5
    dm[bad_zdr] = dm[bad_zdr] * -1
            
    # Set fill to zero
    dm = np.ma.filled(dm, fill_value=0.0)

    # HID ice threshold
    dm = remove_ice(dm, self.fh)

    dm_dict = {"data": dm, "units": "DM [mm]",
                "long_name": "Gatlin Mass-weighted mean diameter", "_FillValue": -32767.0,
                "standard_name": "Gatlin Mass-weighted mean diameter",}
    self.radar.add_field("DM", dm_dict, replace_existing=True)

    return self.radar

# ***************************************************************************************

def add_calc_dsd_sband_tokay_2020(self):

    print('    Calculating Drop-Size Distribution...')

    if self.site == 'NPOL':
        radar_DT = pyart.util.datetime_from_radar(self.radar)
        DT_beg_IPHEX = datetime.datetime(*map(int, ['2014','04','01','0','0','0']))
        DT_end_IPHEX = datetime.datetime(*map(int, ['2014','06','30','23','59','59']))
        DT_beg_OLYMPEX = datetime.datetime(*map(int, ['2015','11','01','0','0','0']))
        DT_end_OLYMPEX = datetime.datetime(*map(int, ['2016','01','31','23','59','59']))
        if (radar_DT >= DT_beg_IPHEX) & (radar_DT <= DT_end_IPHEX):  
            self.dsd_loc = 'iphex'
        elif (radar_DT >= DT_beg_OLYMPEX) & (radar_DT <= DT_end_OLYMPEX): 
            self.dsd_loc = 'olympex'
        else:
            self.dsd_loc = 'wff'

    dm, nw = calc_dsd_sband_tokay_2020(self, self.dz, self.dr, loc=self.dsd_loc)

    # Set fill to zero
    dm = np.ma.filled(dm, fill_value=0.0)
    nw = np.ma.filled(nw, fill_value=0.0)

    # HID ice threshold
    if self.de_ice:
        dm = remove_ice(dm, self.fh)
        nw = remove_ice(nw, self.fh)

    dm_dict = {"data": dm, "units": "DM [mm]",
                "long_name": "Mass-weighted mean diameter", "_FillValue": -32767.0,
                "standard_name": "Mass-weighted mean diameter",}
    self.radar.add_field("DM", dm_dict, replace_existing=True)
    
    nw_dict = {"data": nw, "units": "Log[Nw, m^-3 mm^-1]",
                "long_name": "Normalized intercept parameter", "_FillValue": -32767.0,
                "standard_name": "Normalized intercept parameter",}
    self.radar.add_field("NW", nw_dict, replace_existing=True)

    return self.radar

# ***************************************************************************************

def calc_dsd_sband_tokay_2020(self, dz, zdr, loc='all'):

    """
    Compute dm and nw or (d0 and n2) following the methodology of Tokay et al. 2020
    Works for S-band radars only

    Parameters:
    -----------
    dz: Reflectivity (numpy 2d array)
    zdr: Differential Reflectivity (numpy 2d array)
    
    Keywords:
    -----------
    loc: all (default, string); region or field campaign name (DSD depends on environment)
         user options: wff, alabama, ifloods, iphex, mc3e, olympex, all

    Return:
    -------
    dm and nw (default, numpy array)
    """
    dm = np.zeros((self.radar.nrays, self.radar.ngates), dtype=float)
    nw = np.zeros((self.radar.nrays, self.radar.ngates), dtype=float)
    #dm = 0.0 * dz
    #nw = 0.0 * dz
    dz_lin = dbz_to_zlin(dz)
    
    # Force input string to lower case
    loc = loc.lower()
    
    # Compute dm for valid ZDR
    print('    DSD equation:  ',loc)
    if loc == 'wff':
        high = np.logical_and(zdr > 3.5, zdr <= 4.0)
        dm[high] = get_dm(zdr[high],0.0138,0.1696,1.1592,0.7215)
        low = np.logical_and(zdr <= 3.5, zdr > 0.0)
        dm[low] = get_dm(zdr[low],0.0990,0.6141,1.8364,0.4559)
    elif loc == 'alabama':
        high = np.logical_and(zdr > 3.1, zdr <= 4.0)
        dm[high] = get_dm(zdr[high],0.0138,0.1696,1.1592,0.7215)
        low = np.logical_and(zdr <= 3.1, zdr > 0.0)
        dm[low] = get_dm(zdr[low],0.0782,0.4679,1.5355,0.6377)
    elif loc == 'ifloods':
        high = np.logical_and(zdr > 3.1, zdr <= 4.0)
        dm[high] = get_dm(zdr[high],0.0138,0.1696,1.1592,0.7215)
        low = np.logical_and(zdr <= 3.1, zdr > 0.0)
        dm[low] = get_dm(zdr[low],0.1988,1.0747,2.3786,0.3623)
    elif loc == 'iphex':
        high = np.logical_and(zdr > 2.9, zdr <= 4.0)
        dm[high] = get_dm(zdr[high],0.0138,0.1696,1.1592,0.7215)
        low = np.logical_and(zdr <= 2.9, zdr > 0.0)
        dm[low] = get_dm(zdr[low],0.1887,1.0024,2.3153,0.3834)
    elif loc == 'mc3e':
        high = np.logical_and(zdr > 3.1, zdr <= 4.0)
        dm[high] = get_dm(zdr[high],0.0138,0.1696,1.1592,0.7215)
        low = np.logical_and(zdr <= 3.1, zdr > 0.0)
        dm[low] = get_dm(zdr[low],0.1861,1.0453,2.3804,0.3561)
    elif loc == 'olpymex':
        high = np.logical_and(zdr > 2.7, zdr <= 4.0)
        dm[high] = get_dm(zdr[high],0.0138,0.1696,1.1592,0.7215)
        low = np.logical_and(zdr <= 2.7, zdr > 0.0)
        dm[low] = get_dm(zdr[low],0.2209,1.1577,2.3162,0.3486)
    elif loc == 'all':
        good_zr = np.logical_and(zdr > 0.0, zdr <= 4.0)
        dm[good_zr] = get_dm(zdr[good_zr],0.0138,0.1696,1.1592,0.7215)
        
    # Compute nw for valid dm and log(nw)
    dm_range = np.logical_and(dm >= 0.5, dm <= 4.0)
    nw[dm_range] = 35.43 * dz_lin[dm_range] * dm[dm_range]**-7.192
    nw[dm_range] = np.log10(nw[dm_range])
    
    # Set dm and nw based on acceptable dm range
    bad_dm = np.less(dm,0.5)
    nw[bad_dm] = -1.0 * nw[bad_dm]
    dm[bad_dm] = -1.0 * dm[bad_dm]
    dm4 = np.greater(dm,4)
    nw[dm4] = -1.0 * nw[dm4]
    dm[dm4] = -1.0 * dm[dm4]
    
    # Set nw based on acceptable nw range
    bad_nw = np.less(nw,0.5)
    nw[bad_nw] = -1.0 * nw[bad_nw]
    nw6 = np.greater(nw,6)
    nw[nw6] = -1.0 * nw[nw6]
    
    return dm, nw

# ***************************************************************************************

def get_dm(zdr,a,b,c,d):
    
    return a * zdr**3 - b * zdr**2 + c * zdr + d

# ***************************************************************************************

def get_bringi_rainrate(self,rp,dbz,zdr,kdp,rhv,hid):

    #Calculates DSD fields to assign a rain rate.  

    #Disdrometer-based Z-R coefficients
    #a1 = 0.024285, b1 = 0.6895, Z = 219 Z^1.45
    #a1 = 0.017, b1 = 0.7143, Z = 300 Z^1.4 
    #a1 = 0.036. b1 = 0.6250, Z = 200 R^1.6 
    #a_dsd = (1.0/a1)**(1./b1)
    #b_dsd = (1.0/b1)

    #Check to see if DP variables can be used to calculate 
    #the rain rate. We need D0, Nw and mu to calculate the 
    #Polarimetric ZR

    zh = 10.**(0.1*dbz)     
    xi_dr = 10.**(0.1*zdr)

    # New
    # Initialize with default Z-R
    a1 = 0.017
    b1 = 0.7143  # Z = 300 R^1.4
    a_dsd = (1.0/a1)**(1./b1)
    b_dsd = (1.0/b1)
    
    # Default Z-R for pixels above -20 dBZ
    default_mask = dbz > -20
    x1 = 0.1*(dbz[default_mask] - 10*np.log10(a_dsd))/b_dsd
    rp[default_mask] = 10**x1
    # END New

    d0 = np.zeros((self.radar.nrays, self.radar.ngates), dtype=float)
    dm = np.zeros((self.radar.nrays, self.radar.ngates), dtype=float)
    nw = np.zeros((self.radar.nrays, self.radar.ngates), dtype=float)
    logNw = np.zeros((self.radar.nrays, self.radar.ngates), dtype=float)
    mu = np.ones((self.radar.nrays, self.radar.ngates), dtype=float) * 3.0
    beta = 0
    method = np.zeros_like(dbz, dtype=int)  # 0 = missing

    # Light rain rates with noisy Zd
    light_rain = np.logical_and(zdr >= -0.5, zdr < 0.2)
    nw[light_rain] = get_nw_light(zh[light_rain],xi_dr[light_rain])
    
    # Light rain rates with modest kdp
    modest_kdp = np.logical_and(kdp < 0.3, zdr >= 0.2, zdr < 0.5)
    nw[modest_kdp] = get_nw_modest(zdr[modest_kdp],zh[modest_kdp],xi_dr[modest_kdp])
    
    # Moderate rain rates
    moderate_rr = np.logical_and(kdp < 0.3, zdr >= 0.5)
    nw[moderate_rr] = get_moderate_nw(zdr[moderate_rr],zh[moderate_rr])
    
    # Heavy rain rates
    heavy_rr = np.logical_and(dbz >= 35, kdp >= 0.3, zdr >= 0.2)
    nw[heavy_rr], mu[heavy_rr] = get_heavy_nw(zdr[heavy_rr],kdp[heavy_rr],zh[heavy_rr],xi_dr[heavy_rr])
           
    # Calculate the coefficient a' in Z = a' * R^1.5 using the DSD
    # parameters. First, calculate f(mu)
    rp = get_polzr_rainrate(dbz,nw,mu)

    # New
    # Add IDL-style quality control
    rhv_thresh = 0.75
    kdp_thresh = -1.0
    
    # Apply quality control after calculating rain rates
    quality_mask = np.logical_or(
        np.logical_and(rhv < rhv_thresh, kdp < kdp_thresh),
        rp == 0
    )
    
    # Set poor quality pixels to missing/zero
    rp[quality_mask] = 0.0
    # End New

    nw = np.log10(nw)

    # Set method values as you process each category
    method[light_rain] = 2      # Light rain, noisy Zdr
    method[modest_kdp] = 3      # Light rain w/modest Kdp  
    method[moderate_rr] = 4     # Moderate rain
    method[heavy_rr] = 5        # Heavy rain
    
    return rp, nw, method

# ***************************************************************************************

def get_nw_light(zh,xi_dr):

    d0 = 0.6096*(zh**0.0516)*(xi_dr**3.111)
    nw = (21*zh)/d0**7.3529
    mu = 3.0
    dm = d0 * ((4+mu)/(3.67+mu))
    
    return nw

# ***************************************************************************************

def get_nw_modest(zdr,zh,xi_dr):

    x1 = ((zdr - 0.2)/0.3) * 1.81 * zdr**(0.486)
    x2 = ((0.5-zdr)/0.3) * 0.6096*zh**(0.0516) * xi_dr**(3.111)
    d0 = x1 + x2
    nw = (21*zh)/d0**7.3529
    mu = 3.0
    dm = d0 * ((4+mu)/(3.67+mu))
    
    return nw

# ***************************************************************************************

def get_moderate_nw(zdr,zh):

    d0 = 1.81*zdr**0.486
    nw = (21*zh)/d0**7.3529
    mu = 3.0
    dm = d0 * ((4+mu)/(3.67+mu))
    
    return nw

# ***************************************************************************************

def get_heavy_nw(zdr,kdp,zh,xi_dr):

    beta = 2.08*zh**(-0.365) * kdp**(0.38) * xi_dr**(0.965)
    a1 = 0.56
    b1 = 0.064
    c1 = 0.024*beta**(-1.42)
    d0 = a1 * zh**b1 * xi_dr**c1
    a2 = 3.29
    b2 = 0.058
    c2 = -0.023 * beta**(-1.389)
    logNw = a2 * zh**b2 * xi_dr**c2
    nw = 10**(logNw)
    a3 = 203. * beta**(1.89)
    b3 = 2.23 * beta**(0.0388)
    c3 = 3.16 * beta**(-0.0463)
    d3 = 0.374 * beta**(-0.355)
    x1 = a3 * (d0**b3)/(xi_dr-1)
    x2 = c3 * (xi_dr**d3)
    mu = x1 - x2
    dm = d0 * ((4+mu)/(3.67+mu))    
    
    return nw, mu

# ***************************************************************************************

def get_bringi_rainrate_nw(rp,dbz,zdr,kdp,rhv,nw,fh):

    # Calculate the coefficient a' in Z = a' * R^1.5 using the DSD
    # parameters. First, calculate f(mu)
    mu = 3.0
    nw = 10**nw
    rp = get_polzr_rainrate(dbz,nw,mu)
    
    return rp

# ***************************************************************************************

def get_polzr_rainrate(dbz,nw,mu):
    
    # From eq. A.25 in Bring et al. 2004
    x1 = 6.0 * (3.67 + mu)**(4+mu)
    x2 = (3.67**4) * gamma(mu+4)
    f_mu = x1/x2

    # From eq. A.23 in Bring et al. 2004
    x3 = f_mu * gamma(7+mu)
    x4 = (3.67+mu)**(7+mu)
    fz_mu = x3/x4

    # From eq. A.24 in Bring et al. 2004
    x5  = np.pi * 0.0006 * 3.78 * f_mu
    x6  = gamma(4.67 + mu) / (3.67+mu)**(4.67+mu)

    fr_mu = x5 * x6
    
    a_mu = fz_mu / (fr_mu**(1.5))

    # Now, the new A parameter for the Z-R relation is given by:
    # a' = a_mu/(nw^1.5) 

    a_prime = a_mu/(nw**0.5)
    b = 1.5
    rp =  get_zr_rain(dbz, a_prime, b)

    return rp

# ***************************************************************************************

def get_zr_rain(dbz, a, b):
    
    # Set max_dbz dB as maximum reasonable reflectivity
    max_dbz = 55
    dbz_max = np.greater_equal(dbz,max_dbz)
    dbz[dbz_max] = max_dbz
    
    # Now calculate the rain rate from the pass dBZ value
    zh = 10**(dbz/10.0)
    rp = (zh/a)**(1.0/b)
    
    return rp

# ***************************************************************************************

def remove_ice(fl,hid):
    
    hid_ice = [0, 3, 4, 5, 6, 7, 8, 9]
    for xice in hid_ice:
        ice = np.equal(hid, xice)
        fl[ice] = -999
        
    return fl

# ***************************************************************************************

def set_low_dbz(fl,zz):

    #Use raw reflectivity since corrected reflectivity masks values <= 5
    low_dbz = np.logical_and(zz > 0, zz <= 5)
    fl[low_dbz] = 0.0
    
    return fl

# ***************************************************************************************

def mask_beyond_150(self):

    """
    Filter out any data outside 150 KM set to -32767.0
    """
    
    sector = {'hmin': None, 'hmax': None,
              'rmin': 150 * 1000, 'rmax':  None,
              'azmin': None, 'azmax': None,
              'elmin': None, 'elmax': None}
    
    beyond_flag = np.ma.ones((self.radar.nrays, self.radar.ngates), dtype=int)
    
    # check for altitude limits
    if sector['hmin'] is not None:
        beyond_flag[self.radar.gate_altitude['data'] < sector['hmin']] = 0
    if sector['hmax'] is not None:
        beyond_flag[self.radar.gate_altitude['data'] > sector['hmax']] = 0

    # check for range limits

    if sector['rmin'] is not None:
        beyond_flag[:, self.radar.range['data'] < sector['rmin']] = 0

    if sector['rmax'] is not None:
        beyond_flag[:, self.radar.range['data'] > sector['rmax']] = 0

    # check elevation angle limits
    if sector['elmin'] is not None:
        beyond_flag[self.radar.elevation['data'] < sector['elmin'], :] = 0

    if sector['elmax'] is not None:
        beyond_flag[self.radar.elevation['data'] > sector['elmax'], :] = 0

    # check min and max azimuth angle
    if sector['azmin'] is not None and sector['azmax'] is not None:
        if sector['azmin'] <= sector['azmax']:
            beyond_flag[self.radar.azimuth['data'] < sector['azmin'], :] = 0
            beyond_flag[self.radar.azimuth['data'] > sector['azmax'], :] = 0
        if sector['azmin'] > sector['azmax']:
            beyond_flag[np.logical_and(
            self.radar.azimuth['data'] < sector['azmin'],
            self.radar.azimuth['data'] > sector['azmax']), :] = 0
    elif sector['azmin'] is not None:
        beyond_flag[self.radar.azimuth['data'] < sector['azmin'], :] = 0
    elif sector['azmax'] is not None:
        beyond_flag[self.radar.azimuth['data'] > sector['azmax'], :] = 0

    beyond_field = beyond_flag
    apply_beyond = np.equal(beyond_field,1)

    fields = []
    cm_fields = ['FH','FW','RC','RP','RT','MW','MI','DM','NW','EC']
    sfields = ['FH','FW','MW','MI']
    for fld in cm_fields:
        if fld in self.radar.fields.keys():
            fields.append(fld)
    for fld in fields:
        nf = self.radar.fields[fld]['data']
        nf[apply_beyond] = -32767.0
        self.radar.add_field_like(fld,fld,nf,replace_existing=True)

    return self.radar

# ***************************************************************************************

def set_blockage(self, sector_dict):

    """
    Set known blockages to -888
    """

    for k in range(len(sector_dict)):
        
        sector = sector_dict[k]
        
        block_flag = np.ma.ones((self.radar.nrays, self.radar.ngates), dtype=int)
    
        # check for altitude limits
        if sector['hmin'] is not None:
            block_flag[self.radar.gate_altitude['data'] < sector['hmin']] = 0
        if sector['hmax'] is not None:
            block_flag[self.radar.gate_altitude['data'] > sector['hmax']] = 0

        # check for range limits

        if sector['rmin'] is not None:
            block_flag[:, self.radar.range['data'] < sector['rmin']] = 0

        if sector['rmax'] is not None:
            block_flag[:, self.radar.range['data'] > sector['rmax']] = 0

        # check elevation angle limits
        if sector['elmin'] is not None:
            block_flag[self.radar.elevation['data'] < sector['elmin'], :] = 0

        if sector['elmax'] is not None:
            block_flag[self.radar.elevation['data'] > sector['elmax'], :] = 0

        # check min and max azimuth angle
        if sector['azmin'] is not None and sector['azmax'] is not None:
            if sector['azmin'] <= sector['azmax']:
                block_flag[self.radar.azimuth['data'] < sector['azmin'], :] = 0
                block_flag[self.radar.azimuth['data'] > sector['azmax'], :] = 0
            if sector['azmin'] > sector['azmax']:
                block_flag[np.logical_and(
                self.radar.azimuth['data'] < sector['azmin'],
                self.radar.azimuth['data'] > sector['azmax']), :] = 0
        elif sector['azmin'] is not None:
            block_flag[self.radar.azimuth['data'] < sector['azmin'], :] = 0
        elif sector['azmax'] is not None:
            block_flag[self.radar.azimuth['data'] > sector['azmax'], :] = 0
         
        globals()['block_flag_%s' % k] = block_flag 
    
    block_flag = np.ma.zeros((self.radar.nrays, self.radar.ngates), dtype=int)
    for k in range(len(sector_dict)):
        globals()['apply_block_%s' % k] = np.equal(globals()['block_flag_%s' % k],1)
        block_flag[globals()['apply_block_%s' % k]] = 1
    
    block_field = block_flag
    apply_block = np.equal(block_flag,1)
    
    fields = []
    all_fields = ['CZ','DR','KD','PH','RH','SD','SW','VR','FS','FW','RC','RP','MW','MI','DM','NW']
    for fld in all_fields:
        if fld in self.radar.fields.keys():
            fields.append(fld)
    for fld in fields:
        nf = self.radar.fields[fld]['data']
        nf[apply_block] = -888
        self.radar.add_field_like(fld,fld,nf,replace_existing=True)
    
    block_dict = {"data": block_field, "units": "0: False, 1: True",
                  "long_name": "BLOCK", "_FillValue": -32767.0,
                  "standard_name": "BLOCK",}
    self.radar.add_field("BLOCK", block_dict, replace_existing=False)
    
    return self.radar

# ***************************************************************************************

def set_missing(self):

    zero_list = ['DM','NW','RC','RP','RT']

    for fld in self.radar.fields:
        nf = self.radar.fields[fld]['data']
        if 'units' not in self.radar.fields[fld].keys():
            self.radar.fields[fld]['units'] = ''
        if 'long_name' not in self.radar.fields[fld].keys():
            self.radar.fields[fld]['long_name'] = ''    
        if 'standard_name' not in self.radar.fields[fld].keys():
            self.radar.fields[fld]['standard_name'] = ''    
        if fld in zero_list:
            fill_value = 0.0
        else:
            fill_value = -32767.0
        field_dict = {'data': nf,
                  'units': self.radar.fields[fld]['units'],
                  'long_name': self.radar.fields[fld]['long_name'],
                  'standard_name': self.radar.fields[fld]['standard_name'],
                  '_FillValue': fill_value}
        self.radar.add_field(fld,field_dict,replace_existing=True)

    return self.radar

# ***************************************************************************************

def get_conv_strat(self):
    
    # interpolate to grid
    cs_grid = pyart.map.grid_from_radars(
    (self.radar,), grid_shape=(1, 201, 201),
    grid_limits=((0, 10000), (-200000.0, 200000.0), (-200000.0, 200000.0)),
    fields=['CZ'])

    # get dx dy
    dx = cs_grid.x['data'][1] - cs_grid.x['data'][0]
    dy = cs_grid.y['data'][1] - cs_grid.y['data'][0]

    # convective stratiform classification
    convsf_dict = pyart.retrieve.conv_strat_yuter(cs_grid, dx, dy, refl_field='CZ', always_core_thres=40,
                                              bkg_rad_km=20, use_cosine=True, max_diff=5, zero_diff_cos_val=55,
                                              weak_echo_thres=10, max_conv_rad_km=2)

    # add to grid object
    # mask zero values (no surface echo)
    convsf_masked = np.ma.masked_equal(convsf_dict['convsf']['data'], 0)
    # mask 3 values (weak echo)
    convsf_masked = np.ma.masked_equal(convsf_masked, 3)
    # add dimension to array to add to grid object
    convsf_dict['convsf']['data'] = convsf_masked[None,:,:]
    # add field
    cs_grid.add_field('convsf', convsf_dict['convsf'], replace_existing=True)

    self.ds = cs_grid.to_xarray()
    self.cs_grid = cs_grid

    if self.plot_conv_strat == True:
        pi.plot_conv_strat(self)

    

# ***************************************************************************************        

def get_default_product_dict():

    default_product_dict = {'get_cal_file': False, 'cal_dir': './cal_files/',
                            'apply_cal': False, 'ref_cal': 0.0, 'zdr_cal': 0.0, 
                            'do_HID_summer': True,
                            'do_HID_winter': False,
                            'get_echo_class': False,
                            'no_temp': False,
                            'snthresh': -30,
                            'do_mass': True,
                            'de_ice': True,
                            'do_RC': True,
                            'do_RT': True,
                            'do_RP': True,
                            'do_RA': False,
                            'do_tokay_DSD': True,
                            'dsd_loc': 'all',
                            'do_150_mask': True,
                            'do_block_mask': False,
                            'get_Bringi_kdp': False,
                            'max_range': 200, 
                            'max_height': 10,
                            'sweeps_to_plot': [0],
                            'output_cf': False,
                            'output_grid': False,
                            'cf_dir': './cf/',
                            'grid_dir': './grid',
                            'output_fields': ['DZ', 'CZ', 'VR', 'DR', 'KD', 
                                              'PH', 'RH', 'SD', 'SQ', 'FH',
                                              'RC', 'DM', 'NW', 'MW', 'MI',
                                              'RP', 'FW'],
                            'plot_images': True,
                            'png': True,
                            'plot_fast': False,
                            'mask_outside': True,
                            'plot_single': True,
                            'plot_multi': False,
                            'fields_to_plot': ['CZ', 'DR', 'KD', 'RH', 'RC', 'DM', 'NW', 'FH', 'RP'],
                            'plot_dir': './plots/', 'add_logos': True,
                            'use_sounding': True,
                            'sounding_type': 'ruc_archive',
                            'sounding_dir': './sounding/'}

    return default_product_dict

# ***************************************************************************************
def get_kdp(self):

    """
    Wrapper for calculating Kdp using csu_kdp.calc_kdp_bringi from CSU_RadarTools
    Thank Timothy Lang et al.
    Parameters:
    -----------
    radar: pyart radar object
    ref_field_name: name of reflectivty field (should be QC'd)
    phi_field_name: name of PhiDP field (should be unfolded)

    Return
    ------
    radar: radar object with KDPB, PHIDPB and STDPHIDP added to original

    NOTE: KDPB: Bringi Kdp, PHIDPB: Bringi-filtered PhiDP, STDPHIB: Std-dev of PhiDP
    """
#    DZ = cm.extract_unmasked_data(self.radar, self.ref_field_name)
#    DP = cm.extract_unmasked_data(self.radar, self.phi_field_name)
#    DZ = self.radar.fields[self.ref_field_name]['data'].copy()
#    DP = self.radar.fields[self.phi_field_name]['data'].copy()

    try:
        print('    Getting new Kdp...')
        std_list  = ['AL1','JG1','MC1','NT1','PE1','SF1','ST1','SV1','TM1','NPOL']
        if self.site in std_list:
            try:
                DZ = cm.extract_unmasked_data(self.radar, self.ref_field_name)
                DP = cm.extract_unmasked_data(self.radar, self.phi_field_name)
            except:
                DZ = self.radar.fields['DZ']['data'].copy()
                DP = self.radar.fields['PH']['data'].copy()
            window=4
            std_gate=15
            nfilter=1
        else:
            try:
                DZ = cm.extract_unmasked_data(self.radar, self.ref_field_name)
                DP = cm.extract_unmasked_data(self.radar, self.phi_field_name)
            except:
                DZ = self.radar.fields['DZ']['data'].copy()
                DP = self.radar.fields['PH']['data'].copy()
            window=4
            std_gate=15
            nfilter=1

        # Range needs to be supplied as a variable, with same shape as DZ
        rng2d, az2d = np.meshgrid(self.radar.range['data'], self.radar.azimuth['data'])
        gate_spacing = self.radar.range['meters_between_gates']

        KDPB, PHIDPB, STDPHIB = csu_kdp.calc_kdp_bringi(dp=DP, dz=DZ, rng=rng2d/1000.0, 
                                                        thsd=25, gs=gate_spacing, 
                                                        window=window, nfilter=nfilter, 
                                                        std_gate=std_gate)

        self.radar = cm.add_field_to_radar_object(KDPB, self.radar, field_name='KD', 
		        units='deg/km',
		        long_name='Specific Differential Phase (Bringi)',
		        standard_name='Specific Differential Phase (Bringi)',
		        dz_field=self.ref_field_name)
    except:
        if 'KD' in self.radar.fields.keys():  
            print('    Existing Kdp...')
            kd = self.radar.fields['KD']['data'].copy()
        else:
            print('    Nan Kdp...')            
            kd = self.radar.fields['CZ']['data'].copy()
            kd = kd * 0 - 32767.0

        self.radar = cm.add_field_to_radar_object(kd, self.radar, field_name='KD', 
		        units='deg/km',
		        long_name='Specific Differential Phase',
		        standard_name='Specific Differential Phase',
		        dz_field=self.ref_field_name)

    return self.radar

# ***************************************************************************************
